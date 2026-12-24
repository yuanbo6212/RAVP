"""Run the locked V59 transfer anchors with a native long-horizon single-path control."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
from itertools import permutations
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import run_staggered_transfer_v59 as parent
from ravp import phase_single_v60


V59_LOCK = 'c60a43e47a357baf72e564cef68b1e33031bb256b9a1866dbb9aa191e8dbc192'
ARMS = ('dense_q24', 'phase_single_q24', 'staggered_v58')
ORDERS = tuple(permutations(ARMS))
SOURCE = ('experiments/run_matched_long_v60.py', 'ravp/phase_single_v60.py',
          'ravp/flow_candidates_v6.py', 'ravp/planner_window_v14.py',
          'ravp/execution_recovery_resume_v21.py', 'ravp/planner_recovery_resume_v19.py') + parent.FILES
FIRST_INPUT = ('request_id', 't', 'state', 'mask', 'history_key', 'tracking', 'planned_t', 'planned_state',
               'planned_mode_tracking', 'planned_mode_raw_miss_count', 'forecast_waiting_states')


def archive_inputs(lockfile, original):
    lock = parent.read(lockfile)
    old = parent.read(original/'summary.json')
    assert parent.sha(lockfile) == V59_LOCK == old['lock_sha256']
    assert lock['source_hashes'] == {f: parent.sha(ROOT/f) for f in lock['source_hashes']}
    assert (lock['transport_ms'], lock['minimum_slot_ms'], lock['candidate_unit_cap']) == (200,100,24)
    assert lock['no_outcome_filter'] and lock['config']['horizon_s'] == 6.
    rows = {(r['geometry'], r['mode']): r['anchor_sha256'] for r in old['rows']}
    assert len(lock['cases']) == 12 and len(rows) == 72
    return lock, rows


def anchors(lockfile, original):
    lock, archived = archive_inputs(lockfile, original)
    receipts = []
    for case in lock['cases']:
        name = case['geometry']
        assert case['modes'] == list(range(6))
        for mode in case['modes']:
            sourcefile = original/'sources'/f'{name}_{mode}_source.json'
            anchorfile = original/'sources'/f'{name}_{mode}_anchor.json'
            dense = parent.read(sourcefile)
            anchor = parent.read(anchorfile)
            assert anchor['source_mode'] == mode and anchor['source_episode_sha256'] == parent.sha(sourcefile)
            assert anchor['input_sha256'] == archived[name, mode] and not anchor['source_future_outcomes_used']
            parent.verify_prefix(dense, case['world'], lock['config'], mode)
            fields = {k: anchor[k] for k in ('checkpoint_id','source_mode','source_episode_path',
                                             'source_episode_sha256','world_file')}
            assert parent.clean(parent.inputs.prefix(dense, fields, lock['config'])) == anchor
            receipts.append(dict(geometry=name, mode=mode, group=case['group'],
                                 anchor_file=anchorfile.name, anchor_file_sha256=parent.sha(anchorfile),
                                 source_file_sha256=parent.sha(sourcefile), input_sha256=anchor['input_sha256'],
                                 order=ORDERS[(mode+int(case['world']['mirror']>0))%len(ORDERS)]))
    return lock, receipts


def register(args):
    _, receipts = anchors(args.v59_lock, args.archive)
    payload = dict(schema='v60_matched_visibility_registration', v59_lock_sha256=V59_LOCK,
                   v59_summary_sha256=parent.sha(args.archive/'summary.json'), arms=ARMS, anchors=receipts,
                   source_sha256={file: parent.sha(ROOT/file) for file in SOURCE},
                   roster='Previously evaluated V59 local layout transfer. All 12 maps, all six modes.',
                   branch_baseline='One physical trajectory for every currently supported mode, six-second native V14 score and Q24 V19 allocation, V6 acceleration phases, retained single nominal suffix.',
                   branch_score='Rank predicted task failure probability first, then posterior-weighted expected missed time plus motion cost. No dense connector or conditional bank.',
                   schedule='200 ms transport plus max(100 ms, measured complete caller time), ceil to 0.1 s tick.',
                   no_outcome_filter=True, cycles='Same inherited .8 s history per case, arm order counterbalanced.',
                   primary='Mission completion at original deadline, all 72 paired cases. Six perturbation blocks for paired bootstrap.',
                   secondary='Uninterrupted, second loss, P95 longest miss and confirmation delays, first/all caller P95, release ticks, paired common confirmations, and preregistered same-actual-first-release descriptive stratum.')
    parent.write(args.out, parent.clean(payload))
    print('V60 registration', parent.sha(args.out), flush=True)


def measured_single():
    wall = parent.old.retention.prior.wall
    with patch.object(parent.old.runtime, 'V20Planner', phase_single_v60.Planner):
        loop = wall.adapted_runtime('wall_clock', 0.)

    def evaluator(world, cfg, _method, anchor, *, work_quota):
        return loop(world, cfg, 'dense', anchor, work_quota=work_quota)
    return evaluator


def capture(case, cfg, anchor, arm, clocked, outfile):
    old = parent.old
    meta = case['world']
    with patch.object(old.runtime, 'resume_episode', clocked):
        raw = parent.clean(old.execute(parent.single.build_corridor, meta, cfg, anchor))
    wall = old.retention.prior.wall.audit(old.normalize(raw), meta, anchor, cfg, 'wall_clock')
    fresh = raw['decisions'][raw['resume']['inherited_requests']:]
    first = fresh[0]
    assert first['t'] == .8 and first['planned_t'] == 1.1
    if arm == 'phase_single_q24':
        for request in fresh:
            info = request['info']
            strategy = info.get('evaluated_policy')
            if not info:
                continue
            assert info['connector']['method'] == 'none' and not info['connector']['attempted']
            assert info['single_visibility']['weight_support'] == request['mask']
            assert info['single_visibility']['horizon_s'] == 6.
            if strategy:
                branch, = strategy['branches']
                assert branch['mask'] == strategy['root_mask'] == request['mask']
    event = raw['recovery_events'][0] if raw['recovery_events'] else None
    tree = False
    if arm == 'staggered_v58' and len(fresh)>1:
        info = fresh[1]['info'].get('traffic_turn', {})
        if info.get('used') and 'events' in info:
            tree = parent.stag.inspect_tree(raw,meta,cfg,anchor['source_mode'])['used']
    with gzip.open(outfile,'wt',encoding='utf8') as stream:
        json.dump(raw,stream,separators=(',',':'),allow_nan=False)
    result = dict(complete=wall['success'], uninterrupted=wall['uninterrupted'], second_loss=wall['secondary'],
                  first_loss=bool(wall['losses']), first_on_time=bool(event and event['recovered_at'] <= event['deadline']+1.e-8),
                  first_confirmation_s=wall['first_confirm_s'], confirmation_delay_s=wall['first_confirmation_delay_s'],
                  longest_miss_s=raw['metrics']['max_no_detection_s'], first_release_s=wall['requests'][0]['actual_release_s'],
                  release_slips=sum(r['slip_ms']>0 for r in wall['requests']), first_ms=wall['requests'][0]['counted_wall_ms'],
                  calls_ms=[r['counted_wall_ms'] for r in wall['requests']],
                  q_peak=max(v['candidate_units'] for v in wall['requests'] if v['candidate_units'] is not None),
                  execution_failure=wall['physical_execution_failure'], cubic_failures=wall['cubic_failures'],
                  physical_intervals=wall['physical_intervals'], tree_used=tree,
                  file=outfile.name, sha256=parent.sha(outfile))
    assert result['q_peak'] <= 24
    return result, {k: first[k] for k in FIRST_INPUT}


def evaluate(job):
    case, cfg, receipt, archive, out = job
    name, mode = receipt['geometry'], receipt['mode']
    anchorfile = archive/'sources'/receipt['anchor_file']
    assert parent.sha(anchorfile) == receipt['anchor_file_sha256']
    anchor = parent.read(anchorfile)
    builders = dict(dense_q24=parent.measured_dense, phase_single_q24=measured_single,
                    staggered_v58=lambda: parent.stag.measured_runtime(True)(0.,0.))
    stats, comparable = {}, []
    for arm in receipt['order']:
        rawfile = out/'episodes'/f'{name}_{mode}_{arm}.json.gz'
        metrics, first = capture(case,cfg,anchor,arm,builders[arm](),rawfile)
        stats[arm] = metrics
        comparable.append(first)
    assert comparable[0] == comparable[1] == comparable[2], (name,mode)
    print(name,mode,[(a, stats[a]['complete'], round(stats[a]['first_ms'],1)) for a in ARMS],flush=True)
    return dict(geometry=name, mode=mode, group=case['group'], input_sha256=anchor['input_sha256'],
                exact_first_inputs=True, **stats)


def quantile(values):
    return float(np.quantile(values,.95)) if len(values) else None


def summarize(rows):
    counts = {}
    for arm in ARMS:
        trials = [r[arm] for r in rows]
        counts[arm] = {k:sum(r[k] for r in trials) for k in ('complete','uninterrupted','second_loss','first_loss','first_on_time')}
        counts[arm].update(tasks=len(trials), q_peak=max(r['q_peak'] for r in trials),
            execution_failures=sum(r['execution_failure'] is not None for r in trials),
            physical_intervals=sum(r['physical_intervals'] for r in trials), tree_used=sum(r['tree_used'] for r in trials),
            cubic_failures=sum(len(r['cubic_failures']) for r in trials),
            first_release=Counter(str(round(r['first_release_s'],1)) for r in trials),
            first_p95_ms=quantile([r['first_ms'] for r in trials]),
            all_p95_ms=quantile([v for r in trials for v in r['calls_ms']]),
            longest_miss_p95_s=quantile([r['longest_miss_s'] for r in trials]),
            confirmation_p95_s=quantile([r['confirmation_delay_s'] for r in trials if r['confirmation_delay_s'] is not None]))
    blocks = defaultdict(list)
    for r in rows:
        blocks[r['group']].append(r)
    assert len(blocks)==6 and all(len(group)==12 for group in blocks.values())
    results = {}
    method = 'staggered_v58'
    for reference in ARMS[:-1]:
        deltas = [np.mean([int(r[method]['complete'])-int(r[reference]['complete']) for r in block])
                  for block in blocks.values()]
        rng = np.random.default_rng(20261126)
        paired = rng.choice(deltas, size=(10000,len(deltas)),replace=True).mean(axis=1)
        same_release = [r for r in rows if r[method]['first_release_s']==r[reference]['first_release_s']]
        shared = [r for r in rows if all(r[a]['first_on_time'] for a in (method,reference))]
        results[reference] = dict(complete_delta_pp=100*np.mean(deltas),ci95_pp=100*np.quantile(paired,(.025,.975)),
            wins=sum(r[method]['complete'] and not r[reference]['complete'] for r in rows),
            reversals=sum(r[reference]['complete'] and not r[method]['complete'] for r in rows),
            same_first_release_n=len(same_release),
            same_first_release_complete={a:sum(r[a]['complete'] for r in same_release) for a in (reference,method)},
            common_confirmation_n=len(shared),
            common_confirmation_p95_s={a:quantile([r[a]['confirmation_delay_s'] for r in shared])
                                       for a in (reference,method)})
    return dict(arms=counts,pairs=results)


def run(args):
    locked = parent.read(args.registration)
    assert tuple(locked['arms']) == ARMS and locked['source_sha256']=={file:parent.sha(ROOT/file) for file in SOURCE}
    assert locked['v59_summary_sha256']==parent.sha(args.archive/'summary.json')
    v59, receipts = anchors(args.v59_lock,args.archive)
    assert locked['anchors'] == parent.clean(receipts)
    by_name = {case['geometry']: case for case in v59['cases']}
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/'episodes').mkdir()
    jobs = [(by_name[r['geometry']],v59['config'],r,args.archive,args.out) for r in receipts]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(evaluate,jobs))
    assert len(rows)==72 and all(r['exact_first_inputs'] for r in rows)
    parent.write(args.out/'summary.json',parent.clean(dict(schema='v60_same_clock_same_q24_three_arm',
        registration_sha256=parent.sha(args.registration),summary=summarize(rows),rows=rows)))
    print(parent.clean(summarize(rows)),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='stage',required=True)
    freeze=sub.add_parser('register')
    replay=sub.add_parser('run')
    for command in (freeze,replay):
        command.add_argument('--v59-lock',type=Path,required=True)
        command.add_argument('--archive',type=Path,required=True)
        command.add_argument('--out',type=Path,required=True)
    replay.add_argument('--registration',type=Path,required=True)
    replay.add_argument('--workers',type=int,default=2)
    args=parser.parse_args()
    (register if args.stage=='register' else run)(args)
