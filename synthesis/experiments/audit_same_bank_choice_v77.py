"""Replay the first physically followed suffix with a pre-observation fixed choice."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import audit_frozen_topology_v76 as audit
from experiments.verify_windows_v2 import predict_world_scalar, visible_scalar
from experiments.verify_windows_v4 import audit_committed_cubic_safety, audit_cubic_segment
from ravp.joint_trunk_v24 import first_status
from ravp.planner_natural_window_v35 import task_risk
from ravp.planner_v2 import Config, Tracking


IO = audit.IO
NATIVE = audit.TREATMENT


def modes(mask):
    return [i for i in range(6) if mask & (1 << i)]


def fingerprint(array):
    return sha256(np.asarray(array, dtype='<f8').tobytes()).hexdigest()


def evaluate_path(path, times, world, config, raw_tracking, mask):
    failures = []
    for start, end, ta, tb in zip(path[:-1], path[1:], times[:-1], times[1:], strict=True):
        try:
            audit_cubic_segment(start, end, tb-ta)
            audit_committed_cubic_safety(world, config, start, end, ta, tb, mask)
        except AssertionError as cause:
            failures.append(dict(start_s=float(ta), reason=str(cause)))
    snapshots = [predict_world_scalar(world, float(t)) for t in times]
    profiles = {}
    for mode in modes(mask):
        hit = [visible_scalar(state, targets[mode], world['static'], [buses[mode]], world['bus_half'], world['altitude'])
               for state, (targets, buses, _) in zip(path, snapshots, strict=True)]
        profile = first_status(hit, times, Tracking(**raw_tracking), Config(**config))
        profiles[mode] = dict(misses_after_release=sum(not detected for detected in hit[1:]), **profile)
    return dict(safe=not failures, failures=failures, profiles=profiles,
                accepted=not failures and not any(task_risk(profile) for profile in profiles.values()))


def replay(raw, ledger, world, config):
    dt = config['dt']
    requests = IO.boundary.fresh(raw)
    first = requests[0]
    first_info = first['info']['early_window']
    followed = [cmd for cmd in ledger['commands'] if cmd['kind']=='retained_suffix' and cmd['physically_followed']]
    assert followed and ledger['first_selection']=='structured' and first_info['issued']
    handoff = followed[0]
    suffix, = [req for req in requests if req['t'] == handoff['request_s']]
    suffix_info = suffix['info']['early_window']
    assert suffix_info['issued'] and suffix_info['stage']=='suffix'
    origin = round(first['planned_t']/dt)
    release_tick = round(suffix['release_t']/dt)
    request_tick = round(suffix['t']/dt)
    cut = first_info['selection']['cut']
    assert release_tick-origin == cut and suffix_info['origin'] == origin and suffix_info['cut'] == cut
    assert first['release_t'] == first['planned_t'] and suffix['release_t'] == suffix['planned_t']
    states = np.asarray([world['initial'], *(frame['state'] for frame in raw['sensors'])])
    bank = np.asarray(first_info['paths'])
    root = first_info['selection']['root']
    assignment = dict(zip(first_info['modes'], first_info['selection']['assignment'], strict=True))
    assert len(assignment) == 6
    np.testing.assert_allclose(states[origin:release_tick+1], bank[root, :cut+1], atol=1.e-8, rtol=0.)
    for row in set(assignment.values()):
        np.testing.assert_array_equal(bank[root, :cut+1], bank[row, :cut+1])
    # Freeze immediately before ingesting the observation used by the native request.
    frames = raw['sensors']
    pre_mask = frames[request_tick-2]['mask_after']
    request_mask = frames[request_tick-1]['mask_after']
    post_mask = frames[release_tick-1]['mask_after']
    assert request_mask == suffix['mask'] and post_mask == suffix['release_mask']
    assert post_mask & request_mask == post_mask and pre_mask & request_mask == request_mask
    prior_mass = defaultdict(float)
    for mode in modes(pre_mask):
        prior_mass[assignment[mode]] += world['weights'][mode]
    fixed = min(prior_mass, key=lambda row: (-prior_mass[row], row))
    native, = {assignment[mode] for mode in modes(request_mask)}
    assert [native] == suffix_info['active_rows']
    assert all(assignment[mode] == native for mode in modes(post_mask))
    paths = {row: bank[row, cut:] for row in (native, fixed)}
    actuated = np.asarray(suffix['execution_states'])
    np.testing.assert_allclose(actuated[:len(paths[native])], paths[native], atol=1.e-8, rtol=0.)
    np.testing.assert_allclose(states[release_tick:release_tick+2], paths[native][:2], atol=1.e-8, rtol=0.)
    assert release_tick+len(paths[native])-1 == round(config['episode_s']/dt)
    times = (release_tick+np.arange(len(paths[native])))*dt
    measured_tracking = suffix['release_tracking']
    outputs = {row: evaluate_path(path, times, world, config, measured_tracking, post_mask) for row, path in paths.items()}
    return dict(geometry=ledger['geometry'], mode=ledger['mode'], request_s=suffix['t'], release_s=suffix['release_t'],
        prior_mask=pre_mask, request_mask=request_mask, release_mask=post_mask, pre_observation_mass=dict(prior_mass),
        bank_sha256=fingerprint(bank), split_state_sha256=fingerprint(states[release_tick]),
        frozen_choice=fixed, observed_choice=native, changed_choice=fixed!=native,
        fixed=outputs[fixed], observed=outputs[native],
        fixed_disposition='continue_locked_row' if outputs[fixed]['accepted'] else 'common_fallback_required')


def main():
    cli = ArgumentParser(description=__doc__)
    for field in ('lock', 'run', 'out'):
        cli.add_argument(f'--{field}', type=Path, required=True)
    args = cli.parse_args()
    lock = IO.read(args.lock)
    summary = IO.read(args.run/'summary.json')
    register = IO.read(args.run/'registration.json')
    raw_summary = IO.read(args.run/'raw_summary.json')
    assert IO.sha(args.lock) == register['lock_sha256']
    assert IO.sha(args.run/'registration.json') == summary['registration_sha256'] == raw_summary['registration_sha256']
    assert IO.sha(args.run/'raw_summary.json') == summary['raw_summary_sha256']
    worlds = {case['geometry']:case['world'] for case in lock['cases']}
    source = {(row['geometry'], row['mode']):row for row in raw_summary['rows']}
    rows = []
    for ledger in summary['branch_traces']:
        if not any(cmd['kind']=='retained_suffix' and cmd['physically_followed'] for cmd in ledger['commands']):
            continue
        record = source[ledger['geometry'], ledger['mode']][NATIVE]
        raw = audit.read_replay(args.run, record)
        assert raw['metrics']['mode'] == ledger['mode']
        rows.append(replay(raw, ledger, worlds[ledger['geometry']], lock['config']))
    assert len(rows) == summary['overall']['activation']['episodes_following_branch'] == 27
    keys = defaultdict(list)
    for row in rows:
        key = (row['geometry'], row['bank_sha256'], row['split_state_sha256'], row['prior_mask'], row['release_s'])
        keys[key].append(row)
    shared = [items for items in keys.values() if len({row['observed_choice'] for row in items}) > 1]
    assert all(len({row['frozen_choice'] for row in items}) == 1 for items in shared)
    counts = Counter(activated_paths=len(rows), changed_choice=sum(row['changed_choice'] for row in rows),
        observed_accepted=sum(row['observed']['accepted'] for row in rows),
        frozen_accepted=sum(row['fixed']['accepted'] for row in rows),
        frozen_needs_fallback=sum(row['fixed_disposition']=='common_fallback_required' for row in rows),
        distinct_observed_rows_same_prior_and_bank_groups=len(shared),
        distinct_observed_rows_same_prior_and_bank_episodes=sum(len(items) for items in shared))
    IO.write(args.out, IO.clean(dict(schema='v77_same_bank_first_action_counterfactual', counts=counts,
        lock_sha256=IO.sha(args.lock), measured_closed_loop_sha256=IO.sha(args.run/'summary.json'),
        scope='Fixed-action first suffix coverage with a scalar safety and terminal tracking audit. Fallback triggers logged; fallback not executed.',
        choice_rule='Before the most recent native request observation, maximize prior mass assigned to an existing row; tie-break by index.',
        shared_groups=[[dict(geometry=row['geometry'], mode=row['mode'], observed_choice=row['observed_choice'])
                        for row in items] for items in shared], rows=rows)))
    print(dict(counts), flush=True)


if __name__ == '__main__':
    main()
