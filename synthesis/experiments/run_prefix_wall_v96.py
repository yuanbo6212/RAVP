"""Run the V92 frozen starts with matched first-recipe ordering and 50/100 ms gates."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from inspect import getsource
from pathlib import Path
import os
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import audit_frozen_topology_v76 as audit
from experiments import run_native_holdout_pairs_v92 as previous
from ravp import prefix_window_v96 as method

TRIAL = previous.trial
V69 = TRIAL.protocol.treatment
IO = previous.IO
CHANNEL = previous.CHANNEL
ARM_SPECS = {f'{order}_{cap}':(order,cap) for cap in method.CAPS for order in method.ORDERS}
ARMS = tuple(ARM_SPECS)
SOURCES = ('experiments/run_prefix_wall_v96.py','ravp/prefix_window_v96.py')


def outcome_audit():
    """Retain physically failed episodes while checking the complete trajectory receipt."""
    original = V69.RUNTIME.audit
    source = method.staged.replace(
        getsource(original),
        "    assert not report['cubic_failures'] and not report['physical_failure'], report\n",
        "",
    )
    scope = dict(original.__globals__)
    exec(compile(source, __file__, "exec"), scope)
    return scope["audit"]


AUDIT_OUTCOMES = outcome_audit()


def frozen_inputs(args):
    lock = IO.read(args.lock)
    roster_path = args.eligibility/'summary.json'
    roster = IO.read(roster_path)
    assert roster['lock_sha256']==IO.sha(args.lock)
    assert (roster['geometries_registered'],roster['anchor_records'])==(16,96)
    digests = {(p['geometry'],p['mode']):p['source']['anchor_sha256']
               for row in roster['rows'] for p in row['anchor_receipts']}
    archive = IO.read(args.reference/'registration.json')
    assert (archive['lock_sha256'],archive['anchor_summary_sha256'])==(IO.sha(args.lock),IO.sha(roster_path))
    assert digests=={(r['geometry'],r['mode']):r['anchor_sha256'] for r in archive['inputs']}
    for path,signature in archive['sources'].items():
        assert IO.sha(ROOT/path)==signature,path
    replay_path = args.reference/'raw_summary.json'
    replay = IO.read(replay_path)
    assert replay['registration_sha256']==IO.sha(args.reference/'registration.json')
    recorded = {(r['geometry'],r['mode']):r[TRIAL.NATIVE]['first_input_sha256'] for r in replay['rows']}
    expected = {(case['geometry'],mode) for case in lock['cases'] for mode in case['modes']}
    assert len(expected)==96 and expected==digests.keys()==recorded.keys()
    jobs,pins = [],[]
    for case in lock['cases']:
        geometry = case['geometry']
        for mode in case['modes']:
            key = geometry,mode
            path = args.eligibility/'sources'/f'{geometry}_{mode}_anchor.json'
            assert IO.sha(path)==digests[key]
            anchor = IO.read(path)
            assert (anchor['anchor_t'],anchor['source_mode'])==(.8,mode)
            jobs.append((len(jobs),case,mode,lock['config'],anchor,recorded[key]))
            pins.append(dict(geometry=geometry,mode=mode,anchor_sha256=digests[key],
                             first_input_sha256=recorded[key],input_sha256=anchor['input_sha256']))
    return jobs,pins,archive,replay_path


def episode(case, mode, cfg, anchor, out, arm, worker, search_core, scorer):
    order,cap = ARM_SPECS[arm]
    gates = method.thresholds(cap)
    coordinator = method.cap_coordinator(order,cap)
    with (patch.multiple(V69,ARMS=('',arm),LATE_COORDINATOR=coordinator,
                         POLICY={arm:(gates['receipt_ms'],gates['commit_ms'])}),
          patch.object(V69.base,'SCORE',scorer),
          patch.object(method.staged,'WAIT_LIMIT_MS',gates['credit_ms']),
          patch.object(V69.RUNTIME,'audit',AUDIT_OUTCOMES)):
        detail, expected = V69.episode(case,mode,cfg,anchor,out,CHANNEL,arm,worker,search_core)
    raw = audit.read_replay(out,detail)
    requests = IO.boundary.fresh(raw)
    first, *later = requests
    assert tuple(first[k] for k in TRIAL.protocol.RUNTIME.FIRST_INPUTS)==expected
    digest = TRIAL.protocol.controls.input_digest(first)
    assert all('kbs_first_wall' not in r['info'] for r in later)
    info = first['info']['kbs_first_wall']
    elapsed = first['external_total_ms']
    assert info['cap_ms']==cap and info['order']==order
    assert first['modeled_compute_ms']==100 and first['transport_ms']==200
    assert first['info']['candidate_work']['total']<=24
    selected = info['commit_source']
    if selected == 'structured':
        assert detail['selection']=='structured' and info['selected_ready_ms']<=gates['commit_ms']
    elif selected == 'scored_fallback':
        assert detail['selection']=='fallback' and info['selected_ready_ms']<=gates['commit_ms']
    else:
        assert selected=='issued_queue' and detail['selection']=='fallback'
        assert info['first_usable_ms'] is None and info['selected_ready_ms'] is None
    return dict(detail,first_input_sha256=digest, first_wall=dict(info,outer_call_ms=elapsed,
        wall_over_cap=elapsed>cap,overshoot_ms=max(0.,elapsed-cap),
        issued_wall_over100_ms=elapsed>100.,first_publication_s=first['release_t'],
        measured_actual_publication=first['execution_states'] is not None))


def run_block(spec):
    jobs,out,caller,search,arms = spec
    if caller is not None:
        os.sched_setaffinity(0,{caller})
    rows = []
    scorer = method.capped_scorer()
    with V69.base.base.process_pool(max_workers=1) as worker:
        if search is not None:
            worker.submit(os.sched_setaffinity,0,{search}).result()
        for index,case,mode,cfg,anchor,archived in jobs:
            shift = index%len(arms)
            order = arms[shift:]+arms[:shift]
            if index//len(arms)%2:
                order = order[::-1]
            row = dict(geometry=case['geometry'],mode=mode,group=case['group'],channel=CHANNEL,
                       input_sha256=anchor['input_sha256'],caller_core=caller,search_core=search,order=order)
            for arm in order:
                row[arm]=episode(case,mode,cfg,anchor,out,arm,worker,search,scorer)
            assert all(row[arm]['first_input_sha256']==archived for arm in arms)
            pools = [row[arm]['worker_completed'].get('ranking',{}).get('pool_sha256') for arm in arms]
            assert len(set(p for p in pools if p is not None))<=1
            IO.write(out/f'{row["geometry"]}_{mode}_paired.json',IO.clean(row))
            rows.append(row)
            print(row['geometry'],mode,[(arm,row[arm]['success'],row[arm]['first_wall']['commit_source'],
                  round(row[arm]['first_plan_ms'],2)) for arm in arms],flush=True)
    return rows


def verify(pair):
    row,out,case,cfg,anchor,arms = pair
    with patch.object(audit,'ARMS',arms):
        return audit.inspect(row,out,case['world'],cfg,anchor)


def wall_summary(rows,arm):
    entries = [row[arm] for row in rows]
    walls = [r['first_wall'] for r in entries]
    useful = [r['first_usable_ms'] for r in walls if r['first_usable_ms'] is not None]
    selected = [r['selected_ready_ms'] for r in walls if r['selected_ready_ms'] is not None]
    changes = [r['worker_completed'].get('ranking',{}) for r in entries]
    ranked = [r for r in changes if r]
    return dict(first_deadline_counts=Counter(r['commit_source'] for r in walls),
                first_over_budget=sum(r['wall_over_cap'] for r in walls),
                first_outer_p95_ms=IO.percentile([r['outer_call_ms'] for r in walls]),
                first_maximum_overshoot_ms=max(r['overshoot_ms'] for r in walls),
                first_usable_count=len(useful),first_usable_p95_ms=IO.percentile(useful),
                selected_ready_count=len(selected),selected_ready_p95_ms=IO.percentile(selected),
                resident_worker_p95_ms=IO.percentile([r['worker_completed']['worker_wall_ms'] for r in entries]),
                modeled_releases_s=Counter(f"{r['first_publication_s']:.1f}" for r in walls),
                first_late_scored_batches=sum(r['attempted_late_score_batches'] for r in walls),
                ranked_first_contexts=len(ranked),
                ranking_changes=sum(r['original_first']!=r['issued_first'] for r in ranked),
                whole_order_changes=sum(r['complete_order_changed'] for r in ranked),
                distinct_view_scores=Counter(r['distinct_scores'] for r in ranked),
                distinct_view_cuts=Counter(r['distinct_view_cuts'] for r in ranked))


def combine(args):
    jobs,pins,frozen,raw_reference = frozen_inputs(args)
    if args.smoke:
        jobs,pins = jobs[:2],pins[:2]
    arms = tuple(args.arms)
    assert len(arms)==len(set(arms))
    if args.cores:
        assert 2<=len(args.cores)<=8 and len(set(args.cores))==len(args.cores)
        assert set(args.cores)<=os.sched_getaffinity(0)
        cpu_pairs = list(zip(args.cores[::2],args.cores[1::2],strict=True))
    else:
        cpu_pairs = [(None,None)]
    args.out.mkdir(parents=True,exist_ok=False)
    registration = args.out/'registration.json'
    IO.write(registration,IO.clean(dict(schema='kbs_v96_v92_prefix_order_first_wall',
        inputs=pins,smoke=args.smoke,arms=arms,core_pairs=cpu_pairs,channel=CHANNEL,
        original_registration_sha256=IO.sha(args.reference/'registration.json'),
        original_raw_summary_sha256=IO.sha(raw_reference),lock_sha256=IO.sha(args.lock),
        anchor_summary_sha256=IO.sha(args.eligibility/'summary.json'),
        source_sha256={path:IO.sha(ROOT/path) for path in (*frozen['sources'],*SOURCES)},
        cap_scope='Cooperative first-request synthesis/admission only. Later V69 logic unchanged.',
        clock=V69.CONTROL.PAIRED.CLOCK, transport_ms=200, nominal_reservation_ms=100,
        candidate_cap=24, recipes=72, max_lp=2, active_gates=[method.thresholds(cap) for cap in method.CAPS],
        comparator='Same V66 geometry eligibility and up to 72 recipes sampled round-robin across every '
                   'legal survey view and release-cut stratum. Retain original V66 ordinals or order '
                   'by expected common-prefix visibility from the inherited end state through the cut '
                   'with the original ordinal as tie break. '
                   'Compute the identical proxy in both arms. Exact LP, continuous physical/window checks '
                   'and subsequent branch code are shared.',
        chronology='Actual final caller return and overshoots recorded. Keep first already-issued '
                   'physical command if no new fallback or branch qualifies by its gate.',
        failure_policy='Retain dynamics and clearance failures in the complete matched roster; verify their receipts.',
        start_utc=datetime.now(timezone.utc).isoformat())))
    specs = [(jobs[i::len(cpu_pairs)],args.out,c,s,arms) for i,(c,s) in enumerate(cpu_pairs)
             if i<len(jobs)]
    if len(specs)==1:
        rows = run_block(specs[0])
    else:
        with ProcessPoolExecutor(max_workers=len(specs)) as pool:
            rows = [row for group in pool.map(run_block,specs) for row in group]
    rows.sort(key=lambda r:(r['geometry'],r['mode']))
    assert len(rows)==len(jobs)
    ledger = args.out/'raw_summary.json'
    IO.write(ledger,IO.clean(dict(registration_sha256=IO.sha(registration),rows=rows)))
    mapping = {(case['geometry'],mode):(case,cfg,anchor) for _,case,mode,cfg,anchor,_ in jobs}
    audit_jobs = [(row,args.out,*mapping[row['geometry'],row['mode']],arms) for row in rows]
    with ProcessPoolExecutor(max_workers=len(specs)) as pool:
        checked = list(pool.map(verify,audit_jobs))
    metrics = {arm:dict(audit.summarize(checked,arm),first_wall=wall_summary(rows,arm)) for arm in arms}
    paired = {}
    if not args.smoke:
        for cap in method.CAPS:
            pair = (f'prefix_visibility_{cap}',f'window_{cap}')
            if set(pair)<=set(arms):
                with patch.multiple(audit,ARMS=pair,TREATMENT=pair[1]):
                    paired[str(cap)] = audit.paired(checked,20000)
    IO.write(args.out/'summary.json',IO.clean(dict(schema='kbs_v96_v92_prefix_order_first_wall_results',
        registration_sha256=IO.sha(registration),raw_summary_sha256=IO.sha(ledger),
        independently_replayed=True,paired_start_hashes=len(rows),arms=arms,
        metrics=metrics,paired=paired)))


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    for name in ('lock','eligibility','reference','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--cores',nargs='+',type=int)
    parser.add_argument('--arms',nargs='+',choices=ARMS,default=ARMS)
    parser.add_argument('--smoke',action='store_true')
    combine(parser.parse_args())
