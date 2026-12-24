"""Measure frozen V69 and dense Q24 on geometric eligibility holdouts."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import os
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import audit_frozen_topology_v76 as audit
from experiments import run_frozen_topology_v76 as protocol


IO = protocol.IO
DENSE, NATIVE = ARMS = ('dense_q24', protocol.TREATMENT)


def run_block(spec):
    with patch.object(protocol, 'ARMS', ARMS):
        return protocol.run_block(spec)


def branch_ledger(raw, world, dt):
    states = np.asarray([world['initial'], *(row['state'] for row in raw['sensors'])])
    requests = IO.boundary.fresh(raw)
    commands = []
    for req in requests:
        window = req['info'].get('early_window', {})
        event = req.get('onboard_release', {})
        selected = req.get('selected_branch') or {}
        start = round(req['release_t']/dt)
        plan = req.get('execution_states')
        if event.get('shared_yaw_v64'):
            kind = 'shared_yaw'
        elif event.get('peer13_applied'):
            kind = 'peer_resplit'
        elif event.get('common_peer35'):
            kind = 'post_observation_common'
        elif event.get('applied'):
            kind = 'validated_release_row'
        elif window.get('issued') and window['stage'] == 'suffix':
            kind = 'retained_suffix'
        elif window.get('issued') and window['stage'] in ('initial', 'common'):
            kind = 'common'
        else:
            continue
        if plan is None:
            plan = []
        observed = (len(plan) >= 2 and start+1 < len(states)
                    and np.allclose(states[start:start+2], plan[:2], atol=1.e-8, rtol=0.))
        branch_source = 'release' if kind in ('shared_yaw', 'peer_resplit', 'post_observation_common',
                   'validated_release_row') else 'request'
        commands.append(dict(kind=kind, request_s=req['t'], release_s=req['release_t'],
            selected_branch=selected.get('tail_id'), request_mask=req['mask'], release_mask=req.get('release_mask'),
            branch_source=branch_source, issued=True, physically_followed=bool(observed)))
    portfolio = requests[0]['info']['v67_portfolio']
    worker = raw['v67_completed_worker']
    return dict(worker_status=worker['search']['status'], recipes=worker['search']['recipes'],
        lp_calls=worker['search']['lp'], generated=worker['generated'],
        certified_by_gate=(portfolio['certified_ready_ms'] is not None and portfolio['certified_ready_ms']<=98.),
        first_selection=portfolio['selection'], first_release_s=requests[0]['release_t'], commands=commands)


def verify(spec):
    row, out, world, config, anchor = spec
    with patch.object(audit, 'ARMS', ARMS):
        tested = audit.inspect(row, out, world, config, anchor)
    raw = audit.read_replay(out, row[NATIVE])
    tested[NATIVE]['branch_ledger'] = branch_ledger(raw, world, config['dt'])
    return tested


def activation(rows):
    rows = [row[NATIVE]['branch_ledger'] for row in rows]
    branches = [c for row in rows for c in row['commands'] if c['kind'] != 'common']
    common = [c for row in rows for c in row['commands'] if c['kind'] == 'common']
    return dict(eligible=len(rows), generated=sum(row['generated'] for row in rows),
        certified=sum(row['certified_by_gate'] for row in rows),
        structured_selected=sum(row['first_selection']=='structured' for row in rows),
        common_issued=len(common), common_followed=sum(c['physically_followed'] for c in common),
        episodes_following_common=sum(any(c['kind']=='common' and c['physically_followed'] for c in row['commands']) for row in rows),
        branch_issued=len(branches), branch_followed=sum(c['physically_followed'] for c in branches),
        episodes_following_branch=sum(any(c['kind']!='common' and c['physically_followed'] for c in row['commands']) for row in rows),
        branch_source_counts=Counter(c['kind'] for c in branches),
        worker_status_counts=Counter(row['worker_status'] for row in rows))


def main():
    cli = ArgumentParser(description=__doc__)
    for arg in ('lock', 'prior', 'out', 'calibration'):
        cli.add_argument(f'--{arg}', type=Path, required=True)
    cli.add_argument('--cores', nargs='+', type=int, default=(20, 21, 22, 23, 24, 25))
    args = cli.parse_args()
    pairs = tuple(zip(args.cores[::2], args.cores[1::2], strict=True))
    assert 1 <= len(pairs) <= 3 and set(args.cores) <= os.sched_getaffinity(0)
    lock, anchors = IO.read(args.lock), IO.read(args.prior/'summary.json')
    assert not lock['outcome_selection'] and anchors['lock_sha256'] == IO.sha(args.lock)
    assert len(lock['cases']) == 8 and anchors['passes'] == len(anchors['gate_audit']) == 48
    channel = lock['channel']
    expected = {(row['geometry'], row['mode']): row['source']['anchor_sha256'] for row in anchors['rows']}
    jobs, inputs = [], []
    for case in lock['cases']:
        name = case['geometry']
        for mode in case['modes']:
            file = args.prior/'sources'/f'{name}_{mode}_anchor.json'
            assert IO.sha(file) == expected[name, mode]
            anchor = IO.read(file)
            jobs.append((len(jobs), case, mode, lock['config'], anchor))
            inputs.append(dict(geometry=name, mode=mode, common_anchor_sha256=expected[name, mode]))
    args.out.mkdir(parents=True)
    registry = args.out/'registration.json'
    sources = (*protocol.SOURCES, 'experiments/run_structural_panel_v77.py', 'experiments/audit_frozen_topology_v76.py')
    IO.write(registry, IO.clean(dict(schema='v77_eligible_native_mechanism_registration',
        lock_sha256=IO.sha(args.lock), prior_sha256=IO.sha(args.prior/'summary.json'),
        start_utc=datetime.now(timezone.utc).isoformat(), calibration=protocol.treatment.calibration(args.calibration),
        sources={name: IO.sha(ROOT/name) for name in sources}, core_pairs=pairs, inputs=inputs, arms=ARMS,
        channel=channel, candidate_cap=24, transport_ms=200, clock=protocol.treatment.CONTROL.PAIRED.CLOCK,
        comparison='Native V69 versus unchanged dense visibility Q24. Methods have different candidate generators.',
        safety_clock='Both arms use measured releases. Pair summaries retain actual agreement at the first issue.',
        no_outcome_filter=True)))
    specs = [(jobs[i::len(pairs)], channel, args.out, caller, search) for i, (caller, search) in enumerate(pairs)]
    with ProcessPoolExecutor(max_workers=len(specs)) as pool:
        rows = [row for group in pool.map(run_block, specs) for row in group]
    rows.sort(key=lambda row: (row['geometry'], row['mode']))
    assert len(rows) == len(jobs) == 48
    IO.write(args.out/'raw_summary.json', IO.clean(dict(registration_sha256=IO.sha(registry), rows=rows)))
    available = {(case['geometry'], mode): (case['world'], cfg, anchor) for _, case, mode, cfg, anchor in jobs}
    with ProcessPoolExecutor(max_workers=len(specs)) as pool:
        verified = list(pool.map(verify, ((row, args.out, *available[row['geometry'], row['mode']]) for row in rows)))
    with patch.object(audit, 'ARMS', ARMS):
        overall = dict(metrics={arm: audit.summarize(verified, arm) for arm in ARMS},
                       pairs=audit.paired(verified, 20000), activation=activation(verified))
        strata = {name: dict(activation=activation(slice_), metrics={arm: audit.summarize(slice_, arm) for arm in ARMS})
                  for name in sorted({row['group'] for row in verified})
                  for slice_ in ([row for row in verified if row['group']==name],)}
    IO.write(args.out/'summary.json', IO.clean(dict(schema='v77_eligible_native_mechanism_measured',
        registration_sha256=IO.sha(registry), raw_summary_sha256=IO.sha(args.out/'raw_summary.json'),
        episodes=len(rows)*len(ARMS), topology_blocks=len(lock['cases']), independently_verified=True,
        overall=overall, strata=strata, branch_traces=[dict(geometry=row['geometry'], mode=row['mode'],
            **row[NATIVE]['branch_ledger']) for row in verified])))


if __name__ == '__main__':
    main()
