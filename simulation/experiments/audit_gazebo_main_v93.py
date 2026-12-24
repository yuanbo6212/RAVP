"""Independently score the V93 experiment from delivered frames and Gazebo poses."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from ravp.planner_v2 import Config, Tracking
from ravp.windows_v2 import segment_aabb_intersects


ARMS = ('window_online','fixed_suffix_q24','dense_q24','elastic_native')
STEP_NS = 100_000_000
NS = 1_000_000_000
FIRST_REQUEST_NS = 800_000_000
ACTOR_ROUTE_TOLERANCE_M = .06


def read(path):
    return json.loads(path.read_bytes())


def timing(values):
    return dict(count=len(values),p95_ms=float(np.percentile(values,95)),p99_ms=float(np.percentile(values,99)),
                max_ms=float(max(values))) if values else None


def delivered_tracking(frames, duration):
    stamps = np.array([row['stamp_ns'] for row in frames],dtype=np.int64)
    available = np.array([row['available_ns'] for row in frames],dtype=np.int64)
    assert np.all(stamps <= available) and np.all(np.diff(available)>=0)
    stamps_grid = np.arange(STEP_NS,round(duration*NS)+1,STEP_NS)
    ids = np.searchsorted(available,stamps_grid,side='right')-1
    detections = np.asarray([row['camera_detected'] for row in frames],bool)
    safe_ids = np.maximum(ids,0)
    seen = (ids>=0)&(stamps[safe_ids]>=stamps_grid-STEP_NS)&detections[safe_ids]
    cfg = Config(episode_s=duration)
    acquired, streak, run, longest = None,0,0,0
    tracker, losses, recoveries = Tracking(),[],[]
    for at, hit in zip(stamps_grid,seen,strict=True):
        now = at/NS
        if acquired is None:
            streak = streak+1 if hit else 0
            if streak>=cfg.reid_frames:
                acquired = now
            continue
        run = 0 if hit else run+1
        longest = max(longest,run)
        prior_loss = tracker.lost
        tracker.update(bool(hit),now,cfg)
        if tracker.lost and not prior_loss:
            losses.append(dict(trigger_s=tracker.loss_trigger,first_miss_s=tracker.first_miss,
                               deadline_s=tracker.deadline))
        if tracker.recovered:
            recoveries.append(dict(confirm_s=now,first_miss_s=tracker.first_miss,
                                   deadline_s=tracker.deadline,elapsed_s=now-tracker.first_miss))
            tracker = Tracking()
    terminal = bool(np.all(seen[-cfg.reid_frames:]))
    return dict(first_confirmation_s=acquired,losses=losses,recoveries=recoveries,
                first_loss_recovered=bool(losses and recoveries),ever_lost=bool(losses),
                true_second_loss=len(losses)>=2,terminal_confirmed=terminal,
                complete=acquired is not None and terminal and len(losses)==len(recoveries),
                longest_lost_s=.1*longest,delivered_detected=int(seen.sum()),delivered_samples=len(seen),raw_rgbd_frames=len(frames))


def measured_pose(truth, case):
    end = round(case['duration_s']*NS)
    records = [r for r in truth['uav'] if 0<=r['stamp_ns']<=end]
    times = np.asarray([r['stamp_ns'] for r in records],dtype=np.int64)
    position = np.asarray([r['position_enu_m'] for r in records])
    velocity = np.asarray([r['velocity_enu_ms'] for r in records])
    spacing = np.diff(times)/NS
    assert times[0] <= 100_000_000 and times[-1]>=end-40_000_000 and np.all(spacing>0)
    all_speed = np.linalg.norm(velocity[:,:2],axis=1)
    all_acceleration = np.linalg.norm(np.diff(velocity[:,:2],axis=0),axis=1)/spacing
    speed = all_speed[times>=FIRST_REQUEST_NS]
    starts_after_request = times[:-1]>=FIRST_REQUEST_NS
    acceleration = all_acceleration[starts_after_request]
    left, right = position[:-1,None,:], position[1:,None,:]
    wall = np.zeros(len(spacing),bool)
    if case['walls']:
        centre = np.asarray([o['xyz_m'] for o in case['walls']])
        half = .5*np.asarray([o['size_m'] for o in case['walls']])
        yaw = np.asarray([o.get('yaw_rad', 0.) for o in case['walls']])
        if np.any(yaw):
            # Test each measured segment in the physical wall's local frame.
            dx, dy, dz = np.moveaxis(position[:,None,:]-centre, -1, 0)
            c, s = np.cos(yaw), np.sin(yaw)
            local = np.stack((c*dx+s*dy, -s*dx+c*dy, dz), axis=-1)
            wall = segment_aabb_intersects(local[:-1],local[1:],-half-.35,half+.35).any(axis=1)
        else:
            wall = segment_aabb_intersects(left,right,centre-half-.35,centre+half+.35).any(axis=1)
    blocker = np.zeros(len(spacing),bool)
    if case['blocker']:
        rows = truth['blocker']
        bt = np.asarray([r['stamp_ns'] for r in rows])
        bp = np.asarray([r['position_enu_m'] for r in rows])
        assert bt[0]<=times[0]+40_000_000 and bt[-1]>=times[-1]-40_000_000
        aligned = np.column_stack([np.interp(times,bt,v) for v in bp.T])
        relative = position-aligned
        half = np.asarray(case['blocker']['half_m'])+.35
        blocker = segment_aabb_intersects(relative[:-1],relative[1:],-half,half)
    return dict(peak_speed_ms=float(max(speed)),peak_acceleration_ms2=float(max(acceleration)),
                intervention_start_s=FIRST_REQUEST_NS/NS,
                initialization_peak_speed_ms=float(max(all_speed[times<FIRST_REQUEST_NS])),
                initialization_peak_acceleration_ms2=float(max(all_acceleration[~starts_after_request])),
                speed_violations=int(np.count_nonzero(speed>3.+1.e-6)),
                acceleration_violations=int(np.count_nonzero(acceleration>1.5+1.e-6)),
                static_clearance_violations=int(wall.sum()),blocker_clearance_violations=int(blocker.sum()),
                uav_pose_samples=len(times),full_measured_envelope=not (
                    np.any(speed>3.+1.e-6) or np.any(acceleration>1.5+1.e-6) or wall.any() or blocker.any()))


def actor_route(truth, case):
    output = {}
    for actor in ('target','blocker'):
        route = case[actor]
        if route is None:
            continue
        rows = [r for r in truth[actor] if r['stamp_ns']<=round(case['duration_s']*NS)]
        clock = np.asarray([r['stamp_ns'] for r in rows])/NS
        positions = np.asarray([r['position_enu_m'] for r in rows])
        expected = np.repeat(np.asarray(route['initial_xyz_m'])[None],len(clock),axis=0)
        intervals = [*route['velocity_schedule'],[case['duration_s'],0.,0.]]
        for (start,vx,vy),(end,_,_) in zip(intervals,intervals[1:]):
            expected[:,:2] += np.clip(clock-start,0.,max(0.,end-start))[:,None]*[vx,vy]
        error = float(np.linalg.norm(positions-expected,axis=1).max())
        motion = float(np.linalg.norm(np.diff(positions,axis=0),axis=-1).sum())
        output[actor] = dict(max_error_m=error,actual_motion_m=motion,route_matches=error<=ACTOR_ROUTE_TOLERANCE_M)
    return output


def audit(folder, case, arm):
    summary_path = folder/'summary.json'
    summary = read(summary_path)
    timeline = read(folder/'timeline.json')
    captured = delivered_tracking(timeline['frames'],case['duration_s'])
    truth = read(folder/'truth_50hz.json')
    physical = measured_pose(truth,case)
    actors = actor_route(truth,case)
    requests = timeline.get('requests',[])
    deliveries = {f['stamp_ns']:f['available_ns'] for f in timeline['frames']}
    for r in requests:
        request_ns = r.get('request_sim_ns')
        if request_ns is None:
            continue
        for actor in ('target','blocker'):
            estimate = r.get(actor) or {}
            assert all(deliveries[stamp]<=request_ns for stamp in estimate.get('camera_frame_ns',[])), folder
    planning = [r['planning_ms'] for r in requests if 'planning_ms' in r] if arm!='elastic_native' else []
    released = [r for r in requests if r.get('command_publish_sim_ns') is not None]
    delay = [(r['command_publish_sim_ns']-r['request_sim_ns'])/1e6 for r in released if 'request_sim_ns' in r]
    active = [r for r in released if r.get('changed_suffix') is True]
    native_receipts = timeline.get('native_applied',[])
    native_age = [(r['command_publish_sim_ns']-r['native_stamp_ns'])/1e6 for r in native_receipts]
    if arm!='elastic_native':
        assert all(r['released_tick']==r['request_tick']+3 for r in released), folder
        assert all(r['command_publish_sim_ns']>=r['released_tick']*STEP_NS for r in released), folder
        assert all(r['planning_ms']<=100.+1.e-8 and r['work_units']<=24 for r in released), folder
    return dict(case=case['case'],arm=arm,task_complete=captured['complete'] and physical['full_measured_envelope'],
                tracking=captured,physical=physical,planning_times=planning,planning=timing(planning),
                actors=actors,actor_route_matches=all(r['route_matches'] for r in actors.values()),
                request_to_publish=timing(delay),native_sample_to_publish=timing(native_age),
                over_100ms=sum(ms>100.+1.e-8 for ms in planning),
                compute_or_transport_missed=sum(r.get('candidate_status')=='compute_or_transport_slot_missed' for r in requests),
                rejected_release=sum((r.get('release_gate') or {}).get('passed') is False for r in requests),
                requests_with_distinct_options=sum(bool(r.get('has_conditional_choice')) for r in requests),
                observation_reuse=sum(r.get('reason')=='retained_observed_suffix' for r in released),
                measured_publications=len(native_receipts) if arm=='elastic_native' else len(released),
                observed_suffix_changes=len(active),
                summary_sha256=sha256(summary_path.read_bytes()).hexdigest(),source=folder.as_posix(),
                production_first_confirmation_s=summary.get('primary_confirmation_s'))


def pair(rows, arms=ARMS):
    treatment = {row['case']:row for row in rows if row['arm']==arms[0]}
    rng = np.random.default_rng(93027)
    results = {}
    for arm in arms[1:]:
        other = {row['case']:row for row in rows if row['arm']==arm}
        cases = sorted(set(treatment)&set(other))
        if not cases:
            continue
        deltas = np.asarray([int(treatment[k]['task_complete'])-int(other[k]['task_complete']) for k in cases])
        sample = deltas[rng.integers(len(cases),size=(20000,len(cases)))].mean(axis=1)
        results[arm] = dict(pairs=len(cases),case_ids=cases,task_finished_delta_pp=100.*float(deltas.mean()),
                            cluster_ci95_pp=(100.*np.percentile(sample,[2.5,97.5])).tolist(),
                            treatment_only=int(np.count_nonzero(deltas>0)),control_only=int(np.count_nonzero(deltas<0)))
    return results


def summarize(rows, registered, arms=ARMS):
    aggregate = {}
    for arm in arms:
        items = [row for row in rows if row['arm']==arm]
        aggregate[arm] = dict(registered=registered,runs=len(items),complete=sum(r['task_complete'] for r in items),
            terminal=sum(r['tracking']['terminal_confirmed'] for r in items),lost_cases=sum(r['tracking']['ever_lost'] for r in items),
            loss_free_or_first_recovered=sum(r['tracking']['first_confirmation_s'] is not None and
                (not r['tracking']['ever_lost'] or r['tracking']['first_loss_recovered']) for r in items),
            timely_first_reacquisition=sum(r['tracking']['first_loss_recovered'] for r in items),
            second_loss_cases=sum(r['tracking']['true_second_loss'] for r in items),
            measured_envelope_passed=sum(r['physical']['full_measured_envelope'] for r in items),
            planning=timing([t for r in items for t in r['planning_times']]),
            longest_gap_p95_s=float(np.percentile([r['tracking']['longest_lost_s'] for r in items],95)) if items else None,
            over_100ms=sum(r['over_100ms'] for r in items),
            compute_or_transport_missed=sum(r['compute_or_transport_missed'] for r in items),
            rejected_release=sum(r['rejected_release'] for r in items),
            requests_with_distinct_options=sum(r['requests_with_distinct_options'] for r in items),
            observation_reuse=sum(r['observation_reuse'] for r in items),
            observed_suffix_changes=sum(r['observed_suffix_changes'] for r in items))
    return aggregate


def matched_routes(rows):
    valid = {r['case'] for r in rows if r['actor_route_matches']}
    for case in tuple(valid):
        if {r['arm'] for r in rows if r['case']==case and r['actor_route_matches']} != set(ARMS):
            valid.remove(case)
    return [r for r in rows if r['case'] in valid]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--registration',type=Path,required=True)
    parser.add_argument('--runs',type=Path,nargs='+',required=True)
    parser.add_argument('--technical-retries',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    lock = read(args.registration)
    cases = {c['case']:c for c in lock['cases'] if not c['development']}
    rows = []
    for case in cases:
        for arm in ARMS:
            found = [p for base in args.runs for p in ((base/case/arm,base/case/arm/'gazebo',base/case/'gazebo')
                     if arm=='elastic_native' else (base/case/arm,))
                     if (p/'truth_50hz.json').is_file() and (p/'summary.json').is_file()]
            if len(found)>1:
                raise ValueError(f'Multiple outcomes for {case}/{arm}')
            if found:
                rows.append(audit(found[0],cases[case],arm))
    clean = matched_routes(rows)
    after_retry, repair_log = [], []
    for r in rows:
        use = r
        if args.technical_retries is not None and not r['actor_route_matches']:
            retry_path = args.technical_retries/r['case']/r['arm']
            assert r['actors']['target']['actual_motion_m']<1.e-8, 'Only stationary actor faults qualify for these reruns'
            if (retry_path/'summary.json').exists():
                new = audit(retry_path,cases[r['case']],r['arm'])
                repair_log.append(dict(original=r['source'],rerun=new))
                if new['actor_route_matches']:
                    use = new
        after_retry.append(use)
    repaired = matched_routes(after_retry)
    aggregate = summarize(clean,len(cases))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(dict(schema='v93_independent_gazebo_main',rows=rows,results=aggregate,
        all_recorded_results=summarize(rows,len(cases)),pair=pair(clean),technical_retries=repair_log,
        route_verified_with_technical_retries=summarize(repaired,len(cases)),retry_pair=pair(repaired),
        registration_sha256=sha256(args.registration.read_bytes()).hexdigest()),indent=2)+'\n',encoding='utf8')
    for arm,row in aggregate.items():
        print(arm,row)


if __name__=='__main__':
    main()
