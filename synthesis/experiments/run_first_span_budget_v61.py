"""Pair direct-span-first against unrestricted V58 on the frozen V59 roster."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import run_matched_long_v60 as match
from ravp import first_span_budget_v61


PARENT = match.parent
ARMS = ('staggered_v58', 'direct_span_v61')
FILES = ('ravp/first_span_budget_v61.py', 'experiments/run_first_span_budget_v61.py') + match.SOURCE


def load(path):
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        return json.load(stream)


def describe(raw):
    first = raw['decisions'][raw['resume']['inherited_requests']]
    early = first['info']['early_window']
    proof = early.get('corridor',{})
    return dict(issued=early['issued'], direct_span=bool(proof.get('single_span')),
                charge=early['charge'], exact_work=first['info']['candidate_work']['total'],
                nominal_path=first['template_states'], first_release=first['release_t'])


def evaluate(job):
    case, cfg, receipt, archive, out = job
    name, mode = receipt['geometry'], receipt['mode']
    anchorfile = archive / 'sources' / receipt['anchor_file']
    assert PARENT.sha(anchorfile) == receipt['anchor_file_sha256']
    anchor = PARENT.read(anchorfile)
    order = ARMS if (mode + int(case['world']['mirror'] > 0)) % 2 == 0 else ARMS[::-1]
    original = PARENT.single.build_corridor
    constructors = {'staggered_v58': original, 'direct_span_v61': first_span_budget_v61.build_corridor}
    metrics, inputs, decision, observations = {}, {}, {}, {}
    for arm in order:
        outfile = out / 'episodes' / f'{name}_{mode}_{arm}.json.gz'
        with patch.object(PARENT.single, 'build_corridor', constructors[arm]):
            # Both arms share the original staggered continuation and audit.
            metrics[arm], inputs[arm] = match.capture(case, cfg, anchor, 'staggered_v58',
                                                       PARENT.stag.measured_runtime(True)(0.,0.), outfile)
        raw = load(outfile)
        decision[arm] = describe(raw)
        observations[arm] = [(s['state'],s['obs'],s['mask']) for s in raw['sensors']] if 'obs' in raw['sensors'][0] else [
            (s['state'],s['observation'],s['mask_after']) for s in raw['sensors']]
    a, b = (decision[k] for k in ARMS)
    equal = dict(input=inputs[ARMS[0]]==inputs[ARMS[1]], nominal=a['nominal_path']==b['nominal_path'],
                 release=a['first_release']==b['first_release'], observation=observations[ARMS[0]]==observations[ARMS[1]],
                 first_charge=a['charge']==b['charge'], first_q=a['exact_work']==b['exact_work'])
    assert equal['input'] and all(r['q_peak']<=24 for r in metrics.values())
    print(name, mode, [(k,r['complete'],round(r['first_ms'],1)) for k,r in metrics.items()], equal, flush=True)
    return dict(geometry=name, group=receipt['group'], mode=mode, input_sha256=anchor['input_sha256'],
                comparison=equal, decision=decision, **metrics)


def figures(rows):
    summary = {}
    for arm in ARMS:
        cases = [r[arm] for r in rows]
        q95 = lambda seq: float(np.quantile(seq,.95)) if seq else None
        summary[arm] = dict(tasks=len(cases), complete=sum(r['complete'] for r in cases),
            uninterrupted=sum(r['uninterrupted'] for r in cases), second_loss=sum(r['second_loss'] for r in cases),
            violations=sum(bool(r['execution_failure'])+len(r['cubic_failures']) for r in cases),
            q_peak=max(r['q_peak'] for r in cases), first_p95_ms=q95([r['first_ms'] for r in cases]),
            all_p95_ms=q95([t for r in cases for t in r['calls_ms']]),
            missed_100=sum(r['first_ms']>100 for r in cases),
            confirmations_p95_s=q95([r['confirmation_delay_s'] for r in cases if r['first_on_time']]),
            longest_miss_p95_s=q95([r['longest_miss_s'] for r in cases]))
    a,b = ARMS
    paired = Counter((int(r[a]['complete']),int(r[b]['complete'])) for r in rows)
    summary['pairs'] = {f'{k[0]}->{k[1]}':v for k,v in paired.items()}
    summary['exact_counts'] = {k:sum(r['comparison'][k] for r in rows) for k in rows[0]['comparison']}
    return summary


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('--lock', type=Path, required=True)
    p.add_argument('--archive', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--pilot', action='store_true', help='Only mode 0 on all layouts')
    args = p.parse_args()
    lock, receipts = match.anchors(args.lock,args.archive)
    outputs = args.out
    outputs.mkdir(parents=True,exist_ok=False)
    (outputs/'episodes').mkdir()
    registration = dict(schema='v61_direct_span_matched_frozen', lock_sha256=PARENT.sha(args.lock),
        archive_sha256=PARENT.sha(args.archive/'summary.json'), arms=ARMS, pilot=args.pilot,
        source_sha256={f:PARENT.sha(ROOT/f) for f in FILES}, anchors=receipts,
        scope='Direct-span candidate only before the original generic early bank and rolling fallback. '
              'Same 200 ms transport, max of measured caller and 100 ms, ceil to 0.1 s tick, Q24; '
              'previously evaluated local-layout transfer roster with no outcome filtering.')
    PARENT.write(outputs/'registration.json',PARENT.clean(registration))
    maps = {x['geometry']:x for x in lock['cases']}
    jobs = [(maps[r['geometry']],lock['config'],r,args.archive,outputs) for r in receipts
            if not args.pilot or r['mode']==0]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        rows = list(executor.map(evaluate,jobs))
    stats = figures(rows)
    PARENT.write(outputs/'summary.json',PARENT.clean(dict(schema='v61_direct_span_measured',
        registration_sha256=PARENT.sha(outputs/'registration.json'), summary=stats, rows=rows)))
    print(stats,flush=True)


if __name__ == '__main__':
    main()
