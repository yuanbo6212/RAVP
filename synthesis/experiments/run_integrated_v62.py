"""Compare first-round and contingent changes in one measured causal rollout."""
from __future__ import annotations

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from math import ceil, isclose
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import run_branch_transfer_v61 as previous
from experiments import run_terminal_grid_v61 as terminal_grid
from ravp import peer13_resplit_v60, single_release_span_v58


BOUNDARY = previous.boundary
STAGGERED = previous.staggered
STOCK_STAGE = STAGGERED.stage_runtime
STOCK_PLANNER = BOUNDARY.planner_type
ARMS = ('original', 'first_only', 'integrated')
CHANNELS = ('archived_exact', 'tolerant_clean', 'false_negative_6p8')
FIRST_INPUTS = ('t', 'state', 'mask', 'history_key', 'tracking', 'planned_t', 'planned_state',
                'planned_mode_tracking', 'planned_mode_raw_miss_count', 'forecast_waiting_states')


def planner_type(enable_contingencies):
    Parent = STOCK_PLANNER('release_selection', None)

    class LivePlanner(Parent, single_release_span_v58.SingleSpanPlanner):
        def reset_episode(self):
            super().reset_episode()
            self._early_seen = False

    if not enable_contingencies:
        return LivePlanner
    with patch.object(BOUNDARY, 'planner_type', return_value=LivePlanner):
        Contingent = previous.joint.combined_planner(None, peer13_resplit_v60.prepare)

    class TimedContingencies(Contingent):
        def onboard_select(self, decision, state, mask, status):
            expired = self.peer13 is not None and round(decision['release_t']/self.d.dt) != self.peer13['origin']
            if expired:
                self.peer13 = None
            template, continuation, trace = super().onboard_select(decision, state, mask, status)
            if expired:
                trace = dict(trace or {}, peer13_reason='measured_release_missed_shared_state')
            return template, continuation, trace

    return TimedContingencies


def add_sensor_and_release_choice(source):
    source = STOCK_STAGE(source)
    edits = {
        '            mask = mask_update(current,mask,mode)':
            '            mask,reported = SENSOR.update(current,mask,mode,tick+1)\n            current[mode] = reported',
        '            seen = bool(det[0,mode])': '            seen = bool(reported[0])',
        "            mask_at_issue = decision['mask']":
            "            mask_at_issue = decision.get('onboard_issue_mask',decision['mask'])",
        "        buffer_start = tick\n        branch = decision['selected_branch']": '''        select_start = time.perf_counter()
        released, conditional, event = planner.onboard_select(
            dict(decision, template_states=cut_template), state, mask, status)
        decision['onboard_select_ms'] = (time.perf_counter()-select_start)*1000
        if event is not None:
            decision['onboard_release'] = event
        if conditional is not None:
            decision['selected_branch'] = conditional
            decision['onboard_issue_mask'] = mask
            decision['applied_template'] = released
            buffer = replay(np.asarray(released,float),state,c.dt)
        buffer_start = tick
        branch = decision['selected_branch']''',
    }
    for before, after in edits.items():
        source = STAGGERED.replace(source, before, after)
    return source


def live_runtime(sensor, planner):
    with patch.object(STAGGERED, 'stage_runtime', add_sensor_and_release_choice):
        run = STAGGERED.measured_runtime(True)(0., 0.)
    run.__globals__.update(V21Planner=planner, SENSOR=sensor)
    return run


def json_keys(value):
    """Convert solver-generated NumPy mode keys without changing the live ledger."""
    if isinstance(value, dict):
        return {k.item() if isinstance(k,np.generic) else k:json_keys(v) for k,v in value.items()}
    if isinstance(value, list):
        return [json_keys(v) for v in value]
    return value


def audit(raw, cfg, meta, anchor, sensor):
    report = previous.check_unstaged(raw, cfg, meta, anchor, sensor)
    histories = raw['sensors']
    requests = BOUNDARY.fresh(raw)
    assert histories[:len(anchor['prefix_sensors'])] == anchor['prefix_sensors']
    assert raw['decisions'][:raw['resume']['inherited_requests']] == anchor['prefix_decisions']
    assert requests
    assert not report['cubic_failures'] and not report['physical_failure'], report
    dt = cfg['dt']
    states = np.asarray([meta['initial'], *[f['state'] for f in histories]])
    stage = next((q['info']['traffic_turn'] for q in requests if 'traffic_turn' in q['info']), {})
    peer_verified, peer_fallback = 0, 0
    for q in requests:
        start = round(q['t']/dt)
        assert (q['transport_ms'], q['modeled_compute_ms'], q['reserved_steps']) == (200, 100, 3)
        assert q['wait_steps'] == ceil((200+q['compute_wall_used_ms'])/(1000*dt)-1.e-10)
        assert isclose(q['release_t'], (start+q['wait_steps'])*dt)
        count = min(q['wait_steps']+1, len(states)-start)
        if count:
            np.testing.assert_allclose(states[start:start+count], q['waiting_states'][:count], rtol=0, atol=1.e-8)
        event = q.get('onboard_release', {})
        if event.get('peer13_applied') or event.get('common_peer35') or event.get('applied'):
            assert event.get('peer13_support', event.get('release_support')) == q['release_mask']
            assert q['onboard_issue_mask'] == q['release_mask']
            assert q['release_mask'] == histories[round(q['release_t']/dt)-1]['mask_after']
            assert q['execution_states'][0] == q['release_state']
        if event.get('common_peer35'):
            path = np.asarray(event['path'])
            clock = q['release_t'] + np.arange(len(path))*dt
            assert all(x['valid'] for x in previous.common.audit_path(path,clock,meta,cfg,q['release_tracking']))
        if event.get('peer13_applied'):
            origin = round(q['release_t']/dt)
            cut = round(event['peer13_later_release_s']/dt)
            sense = round(event['peer13_later_request_s']/dt)
            pair = np.asarray(event['peer13_paths'])
            np.testing.assert_array_equal(pair[0,:cut-origin+1],pair[1,:cut-origin+1])
            assert cut-sense==3
            following = [p for p in requests if round(p['t']/dt)==sense]
            if following and round(following[0]['release_t']/dt)==cut:
                switch = following[0]
                mode = raw['metrics']['mode']
                assert switch['mask'] == histories[sense-1]['mask_after'] == 1<<mode
                assert switch['info']['early_window']['stage']=='suffix'
                np.testing.assert_allclose(states[origin:cut+1],pair[0,:cut-origin+1],atol=1.e-8,rtol=0.)
                expected = pair[(1,3).index(mode),cut-origin:]
                observed = switch['execution_states'][:len(expected)]
                np.testing.assert_allclose(observed,expected,atol=1.e-8,rtol=0.)
                peer_verified += 1
            else:
                peer_fallback += 1
    lost = [s['t'] for s in histories if s['tracking']['loss_trigger']==s['t']]
    first = requests[0]['info']['early_window']
    events = raw['recovery_events']
    return dict(report, success=raw['metrics']['mission_success'], secondary=len(lost)>1, uninterrupted=not lost,
                longest_miss_s=previous.censored_misses(raw,cfg), injections=sum(r['actual_false_negative'] for r in sensor.log),
                first_confirm_s=events[0]['recovered_at'] if events else None,
                first_confirm_delay_s=events[0]['recovery_time_s'] if events else None,
                first_plan_ms=requests[0]['external_total_ms'], all_plan_ms=[q['external_total_ms'] for q in requests],
                release_select_ms=[q['onboard_select_ms'] for q in requests if 'onboard_select_ms' in q],
                first_release_s=requests[0]['release_t'], first_issued=first.get('issued',False),
                first_specialized=bool(first.get('corridor',{}).get('single_span')),
                staged=bool(stage.get('used') and 'events' in stage), stage_reason=stage.get('reason','no_attempt'),
                common=sum(bool(q.get('onboard_release',{}).get('common_peer35')) for q in requests),
                peer13_used=sum(bool(q.get('onboard_release',{}).get('peer13_applied')) for q in requests),
                peer13_verified=peer_verified, peer13_fallback=peer_fallback)


def evaluate(job):
    case, mode, cfg, anchor, output = job
    geometry, meta = case['geometry'], case['world']
    adjust_scout = previous.guide.adaptive(previous.stages.direct, previous.guide.compiler())
    builders = (single_release_span_v58.build_corridor, terminal_grid.run_optimized, terminal_grid.run_optimized)
    order = np.roll(np.arange(len(ARMS)), (mode + case['mirror']) % len(ARMS))
    results = []
    for channel in CHANNELS:
        row = dict(geometry=geometry, mode=mode, group=case['group'], channel=channel,
                   input_sha256=anchor['input_sha256'])
        inputs = []
        for index in order:
            arm = ARMS[index]
            sensor = BOUNDARY.Sensor(BOUNDARY.CHANNELS[channel])
            with patch.object(previous.roster.old.runtime, 'resume_episode', live_runtime(sensor, planner_type(index==2))), \
                    patch.object(previous.stages, 'direct', adjust_scout):
                raw = previous.clean(previous.roster.old.execute(builders[index], meta, cfg, anchor))
            outcome = audit(raw,cfg,meta,anchor,sensor)
            first = BOUNDARY.fresh(raw)[0]
            inputs.append(tuple(first[k] for k in FIRST_INPUTS))
            raw['sensor_delivery'] = previous.clean(sensor.log)
            receipt = previous.store(output/f'{geometry}_{mode}_{channel}_{arm}.json.gz',json_keys(raw))
            row[arm] = dict(outcome, **receipt)
        assert all(v==inputs[0] for v in inputs[1:])
        results.append(row)
    print(geometry,mode,[[int(row[a]['success']) for a in ARMS] for row in results],
          [results[-1][a]['stage_reason'] for a in ARMS],flush=True)
    return results


def grouped(rows):
    q95 = previous.percentile
    summary = {}
    for channel in CHANNELS:
        selected = [r for r in rows if r['channel']==channel]
        stats = summary[channel] = {}
        for arm in ARMS:
            episodes = [r[arm] for r in selected]
            stats[arm] = dict(tasks=len(episodes), success=sum(r['success'] for r in episodes),
                first_plan_p95_ms=q95([r['first_plan_ms'] for r in episodes]),
                all_plan_p95_ms=q95([x for r in episodes for x in r['all_plan_ms']]),
                release_select_p95_ms=q95([x for r in episodes for x in r['release_select_ms']]),
                first_overslots=sum(r['first_plan_ms']>100 for r in episodes),
                first_confirm_delay_p95_s=q95([r['first_confirm_delay_s'] for r in episodes]),
                longest_miss_p95_s=q95([r['longest_miss_s'] for r in episodes]),
                longest_miss_mean_s=np.mean([r['longest_miss_s'] for r in episodes]),
                secondary=sum(r['secondary'] for r in episodes), uninterrupted=sum(r['uninterrupted'] for r in episodes),
                staged=sum(r['staged'] for r in episodes), common=sum(r['common'] for r in episodes),
                peer13=sum(r['peer13_used'] for r in episodes), fault_samples=sum(r['injections'] for r in episodes),
                peer13_verified=sum(r['peer13_verified'] for r in episodes),
                peer13_fallback=sum(r['peer13_fallback'] for r in episodes),
                peak_q=max(r['peak_q'] for r in episodes))
        for a in ARMS[:-1]:
            b = ARMS[-1]
            stats[f'{a}_paired'] = dict(wins=sum(r[b]['success'] and not r[a]['success'] for r in selected),
                                     reversals=sum(r[a]['success'] and not r[b]['success'] for r in selected),
                                     longest_miss_delta_s=np.mean([r[b]['longest_miss_s']-r[a]['longest_miss_s'] for r in selected]))
    return previous.clean(summary)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--lock',type=Path,required=True)
    parser.add_argument('--prior',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--pilot',action='store_true')
    options = parser.parse_args()
    lock = previous.read(options.lock)
    prior = previous.read(options.prior/'summary.json')
    assert prior['lock_sha256'] == previous.sha(options.lock)
    assert lock['sources'] == {k:previous.sha(ROOT/k) for k in lock['sources']}
    expected = {(r['geometry'],r['mode']):r['source']['anchor_sha256']
                for r in prior['rows'] if r['channel']=='archived_exact'}
    options.out.mkdir(parents=True)
    jobs = []
    pins = []
    for case in lock['cases']:
        for mode in case['modes']:
            name = case['geometry']
            if options.pilot and (name not in ('hard_6100','hard_6101') or mode not in (1,3,5)):
                continue
            source = options.prior/'sources'/f'{name}_{mode}_anchor.json'
            assert previous.sha(source) == expected[(name,mode)]
            anchor = previous.read(source)
            jobs.append((case,mode,lock['config'],anchor,options.out))
            pins.append(dict(geometry=name,mode=mode,anchor_sha256=previous.sha(source)))
    inputs = ('experiments/run_integrated_v62.py', 'experiments/run_terminal_grid_v61.py',
              'ravp/first_span_budget_v61.py', 'ravp/terminal_grid_v61.py',
              'ravp/execution_recovery_resume_v21.py', 'experiments/replay_late_replan_v55.py',
              'experiments/replay_release_span_v56.py', 'experiments/replay_observed_turn_v57.py')
    registration = dict(lock_sha256=previous.sha(options.lock), prior_sha256=previous.sha(options.prior/'summary.json'),
                        anchors=pins, arms=ARMS, channels=CHANNELS, pilot=options.pilot,
                        source_sha256={name:previous.sha(ROOT/name) for name in inputs},
                        solver_clock='200ms + max(100ms, caller wall time), quantized to 0.1s')
    previous.write(options.out/'registration.json',previous.clean(registration))
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = [r for group in pool.map(evaluate,jobs) for r in group]
    stats = grouped(rows)
    previous.write(options.out/'summary.json',previous.clean(dict(schema='v62_continuous_integrated',
        registration_sha256=previous.sha(options.out/'registration.json'),rows=rows,summary=stats)))
    print(stats,flush=True)


if __name__ == '__main__':
    main()
