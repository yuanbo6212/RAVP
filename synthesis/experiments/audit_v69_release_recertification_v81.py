"""Revalidate fixed native banks at measured Gazebo release-state errors."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import audit_same_bank_choice_v77 as native
from experiments.verify_windows_v2 import observation_tokens_scalar, predict_world_scalar, visible_scalar
from experiments.verify_windows_v4 import audit_committed_cubic_safety, audit_cubic_segment
from ravp.execution_schedule_v13 import replay
from ravp.joint_trunk_v24 import first_status
from ravp.planner_natural_window_v35 import task_risk
from ravp.planner_v2 import Config, Tracking


IO = native.IO
MODE = native.NATIVE
SCALES = (0.25, .5, 1.)


def measured_offsets(files):
    offsets, exclusions = [], []
    for tag, path in files:
        source = IO.read(path)
        for request in source['requests']:
            tick = request['request_tick']
            actual = request.get('actual_release_state')
            released = request.get('released_tick')
            identity = dict(source=tag, request_tick=tick, native_wait_ticks=3, actual_release_tick=released)
            if actual is None or released != tick+3:
                exclusions.append(dict(identity, reason='unissued' if actual is None else 'different_release_tick'))
                continue
            planned = np.asarray(request['predicted_release_state'])
            delta = np.asarray(actual)-planned
            delta[4] = np.arctan2(np.sin(delta[4]),np.cos(delta[4]))
            assert delta.shape == (5,) and np.isfinite(delta).all()
            offsets.append(dict(identity, offset=delta.tolist(), offset_xy_m=float(np.linalg.norm(delta[:2])),
                offset_vxy_ms=float(np.linalg.norm(delta[2:4])), offset_yaw_rad=float(abs(delta[4]))))
    return offsets, exclusions


def fixed_banks(lock_path, source):
    registration = IO.read(source/'registration.json')
    assert registration['lock_sha256'] == IO.sha(lock_path)
    lock = IO.read(lock_path)
    choice = IO.read(source/'same_bank_choice.json')
    index = {(r['geometry'],r['mode']):r[MODE] for r in IO.read(source/'raw_summary.json')['rows']}
    worlds = {case['geometry']:case['world'] for case in lock['cases']}
    unique = {}
    for row in choice['rows']:
        geometry, mode = row['geometry'],row['mode']
        raw = native.audit.read_replay(source,index[geometry,mode])
        req = IO.boundary.fresh(raw)[0]
        early = req['info']['early_window']
        bank_digest = native.fingerprint(early['paths'])
        assert bank_digest == row['bank_sha256'] and early['issued']
        key = geometry,bank_digest,tuple(req['state']),tuple(req['planned_state']),req['planned_t']
        if key not in unique:
            unique[key] = dict(geometry=geometry, bank_sha256=bank_digest, req=req, world=worlds[geometry], modes=[])
        item = unique[key]
        assert item['req']['mask'] == req['mask'] == 63 and item['req']['tracking'] == req['tracking']
        assert item['req']['forecast_waiting_states'] == req['forecast_waiting_states']
        assert item['req']['info']['early_window']['selection'] == early['selection']
        item['modes'].append(mode)
    assert sum(len(item['modes']) for item in unique.values()) == 27
    return lock['config'], list(unique.values())


def horizon(t0, length, dt):
    return (round(t0/dt)+np.arange(length))*dt


def profiles_of(world, config, status, pending, hold_times, bank, times, assignment):
    _, held_det, _ = observation_tokens_scalar(world, pending, hold_times)
    forecast = [predict_world_scalar(world,float(at)) for at in times]
    output = {}
    for mode, row in assignment.items():
        seen = np.asarray([visible_scalar(state, target[mode], world['static'], [buses[mode]],
                          world['bus_half'], world['altitude'])
                          for state, (target,buses,_) in zip(bank[row],forecast,strict=True)])
        assert held_det[-1][mode] == seen[0]
        tracking = Tracking(**status)
        for k in range(1,len(pending)):
            tracking.update(bool(held_det[k][mode]), float(hold_times[k]), config)
            if tracking.recovered:
                tracking = Tracking()
        output[mode] = (seen, first_status(seen, times, tracking, config))
    return output


def window_end(seen, first_index):
    index = first_index
    while index+1 < len(seen) and seen[index+1]:
        index += 1
    return index


def original_windows(original, changed, cfg, times):
    lost_window, moved = [], []
    for mode, (seen, profile) in original.items():
        current, actual = changed[mode]
        prior_confirmation, new_confirmation = profile['first'],actual['first']
        if prior_confirmation is None:
            if actual['episodes'] > profile['episodes']:
                lost_window.append((mode,'new_loss_in_originally_uninterrupted_profile'))
        elif new_confirmation is None:
            if actual['episodes']:
                lost_window.append((mode,'original_confirmation_window_lost'))
        else:
            frame = round((prior_confirmation-times[0])/cfg.dt)
            assert seen[frame]
            prior_window_end = times[window_end(seen,frame)]
            if new_confirmation > prior_window_end+1.e-8:
                lost_window.append((mode,'confirmation_after_original_visible_window'))
            if new_confirmation != prior_confirmation:
                moved.append((mode,float(new_confirmation-prior_confirmation)))
        samples = 0
        for detected in reversed(seen[-cfg.reid_frames:]):
            if not detected:
                break
            samples += 1
        if samples and not current[-samples:].all():
            lost_window.append((mode,'terminal_visibility_window_lost'))
    return lost_window,moved


def continuous_verification(bank, world, config, times, root, cut, assignment):
    failures = {}
    branches = [(root, slice(0,cut), 63)]
    branches.extend((row,slice(cut,len(times)-1),sum(1<<m for m,r in assignment.items() if r==row))
                    for row in sorted(set(assignment.values())))
    for row, interval, mask in branches:
        for tick in range(interval.start, interval.stop):
            start, end = bank[row,tick:tick+2]
            a, b = times[tick:tick+2]
            for check in ('dynamics','swept_safety'):
                if check in failures:
                    continue
                try:
                    if check=='dynamics':
                        audit_cubic_segment(start,end,float(b-a))
                    else:
                        audit_committed_cubic_safety(world, config, start, end, a, b, mask)
                except AssertionError as err:
                    failures[check] = dict(reason=str(err), start_s=float(a), bank_row=row, mask=mask)
            if len(failures)==2:
                return failures
    return failures


def native_partition(bank, pending, world, hold_times, times, root, request_index, assignment):
    shared = np.concatenate((pending[:-1],bank[root,:request_index+1]))
    stamps = np.concatenate((hold_times[:-1],times[:request_index+1]))
    history, _, _ = observation_tokens_scalar(world,shared,stamps)
    groups = defaultdict(list)
    for mode, tokens in enumerate(history):
        groups[tokens].append(mode)
    kept = sorted(groups.values())
    return kept, len(kept)==6, all(len({assignment[m] for m in members})==1 for members in kept)


def check(bank, pending, world, config, raw_status, times, hold_times, root, cut, request_index, assignment, original):
    common = all(np.array_equal(bank[row,:cut+1],bank[root,:cut+1]) for row in assignment.values())
    groups, six_modes, causal = native_partition(bank,pending,world,hold_times,times,root,request_index,assignment)
    physical = continuous_verification(bank,world,config,times,root,cut,assignment)
    cfg = Config(**config)
    profiles = profiles_of(world,cfg,raw_status,pending,hold_times,bank,times,assignment)
    risks = {mode:profile for mode,(_,profile) in profiles.items() if task_risk(profile)}
    windows, moved = original_windows(original,profiles,cfg,times)
    reasons = []
    if not common: reasons.append('shared_prefix_changes')
    if not six_modes: reasons.append('native_six_way_partition_missing')
    if not causal: reasons.append('indistinguishable_histories_require_different_actions')
    reasons.extend(physical)
    if risks: reasons.append('native_task_risk')
    if windows: reasons.append('original_confirmation_or_terminal_window_lost')
    return dict(grant=not reasons,reasons=reasons,same_common_prefix=common,split_observation_groups=groups,
        assigned_rows_are_nonanticipative=causal,physical_invalid=physical,task_risk=risks,
        missed_original_windows=windows,shifted_confirmation_times_s=moved)


def evaluate(job):
    item, offsets, cfg, core = job
    os.sched_setaffinity(0,{core})
    req, world = item['req'], item['world']
    info = req['info']['early_window']
    bank = np.asarray(info['paths'])
    pending = np.asarray(req['forecast_waiting_states'])
    root, cut = (info['selection'][key] for key in ('root','cut'))
    assignment = dict(zip(info['modes'],info['selection']['assignment'],strict=True))
    dt = cfg['dt']
    times = horizon(req['planned_t'],bank.shape[1],dt)
    hold = horizon(req['t'],len(pending),dt)
    wait = len(pending)-1
    assert wait==3 and times[0]==hold[-1] and np.array_equal(bank[root,0],pending[-1])
    original = profiles_of(world,Config(**cfg),req['tracking'],pending,hold,bank,times,assignment)
    pinned = dict(geometry=item['geometry'],bank_sha256=item['bank_sha256'],covered_certified_runs=item['modes'],
        release_s=float(times[0]),split_request_s=float(times[cut-wait]),split_release_s=float(times[cut]))
    base = check(bank,pending,world,cfg,req['tracking'],times,hold,root,cut,cut-wait,assignment,original)
    assert base['grant'], (pinned,base)
    rows = []
    for offset in offsets:
        for scale in SCALES:
            release = bank[root,0]+scale*np.asarray(offset['offset'])
            shifted = np.asarray([replay(path,release,dt) for path in bank])
            waiting = pending.copy()
            waiting[-1] = release
            result = check(shifted,waiting,world,cfg,req['tracking'],times,hold,root,cut,cut-wait,assignment,original)
            rows.append(dict(offset,scale=scale,**result))
    return dict(pinned,zero_offset=base,rows=rows)


def batch(jobs):
    return [evaluate(job) for job in jobs]


def main():
    cli = ArgumentParser(description=__doc__)
    for field in ('lock','native','out'):
        cli.add_argument(f'--{field}',type=Path,required=True)
    cli.add_argument('--source',action='append',nargs=2,metavar=('LABEL','TIMELINE'),required=True)
    cli.add_argument('--cores',nargs='+',type=int,default=(24,25))
    args = cli.parse_args()
    assert len(args.cores) in (1,2) and len(set(args.cores))==len(args.cores) and set(args.cores)<=os.sched_getaffinity(0)
    files = [(tag,Path(path)) for tag,path in args.source]
    offsets, exclusions = measured_offsets(files)
    cfg,banks = fixed_banks(args.lock,args.native)
    args.out.mkdir(parents=True)
    register = args.out/'registration.json'
    IO.write(register, IO.clean(dict(schema='v81_native_release_recertification_registration',
        lock_sha256=IO.sha(args.lock), bank_archive_sha256=IO.sha(args.native/'same_bank_choice.json'),
        source_sha256={tag:IO.sha(path) for tag,path in files}, runner_sha256=IO.sha(Path(__file__)),
        scales=SCALES, cores=args.cores, alignment='Use real release offsets only at the originally modeled 3-tick clock',
        scope='Offline, same recorded acceleration and yaw-rate increments, original V69 world and camera, no live command.',
        retained_measured_offsets=len(offsets), off_clock_inputs=exclusions)))
    jobs = [(item, offsets,cfg,args.cores[i%len(args.cores)]) for i,item in enumerate(banks)]
    with ProcessPoolExecutor(max_workers=len(args.cores)) as pool:
        results = [row for group in pool.map(batch,[jobs[i::len(args.cores)] for i in range(len(args.cores))]) for row in group]
    by_scale = {}
    for scale in SCALES:
        all_rows = [row for item in results for row in item['rows'] if row['scale']==scale]
        counts = Counter(reason for row in all_rows for reason in row['reasons'])
        by_scale[str(scale)] = dict(unique_evaluations=len(all_rows),granted=sum(r['grant'] for r in all_rows), reasons=counts,
            nonanticipativity_preserved=sum(r['assigned_rows_are_nonanticipative'] for r in all_rows),
            common_prefix_preserved=sum(r['same_common_prefix'] for r in all_rows),
            weighted_granted=sum(len(item['covered_certified_runs'])*sum(row['grant'] for row in item['rows']
                if row['scale']==scale) for item in results),
            weighted_trials=27*len(offsets),
            dynamics_causes=Counter(r['physical_invalid']['dynamics']['reason'] for r in all_rows if 'dynamics' in r['physical_invalid']),
            swept_safety_causes=Counter(r['physical_invalid']['swept_safety']['reason'] for r in all_rows if 'swept_safety' in r['physical_invalid']))
    IO.write(args.out/'summary.json',IO.clean(dict(schema='v81_fixed_native_bank_recertification',
        registration_sha256=IO.sha(register), distinct_banks=len(results), measured_offsets=len(offsets), by_scale=by_scale,
        measured_offset_vectors=offsets, excluded=exclusions, banks=results)))
    print(IO.clean(by_scale),flush=True)


if __name__ == '__main__':
    main()
