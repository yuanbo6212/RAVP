"""Run the unchanged V77 timed paired planners on all locked V92 starts."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import os
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from experiments import run_structural_panel_v77 as trial


IO = trial.IO
ARMS = trial.ARMS
CHANNEL = 'archived_exact'


def compare(lock, eligibility, out, cores, calibration):
    locked = IO.read(lock)
    roster = IO.read(eligibility/'summary.json')
    assert roster['lock_sha256']==IO.sha(lock)
    assert roster['geometries_registered']==16 and roster['anchor_records']==96
    source_by_start = {(p['geometry'],p['mode']):p['source']['anchor_sha256']
                       for row in roster['rows'] for p in row['anchor_receipts']}
    jobs,receipts = [],[]
    for case in locked['cases']:
        for mode in case['modes']:
            name = case['geometry']
            file = eligibility/'sources'/f'{name}_{mode}_anchor.json'
            digest = IO.sha(file)
            assert digest==source_by_start[name,mode]
            anchor = IO.read(file)
            jobs.append((len(jobs),case,mode,locked['config'],anchor))
            receipts.append(dict(geometry=name,mode=mode,anchor_sha256=digest))
    assert len(jobs)==len(source_by_start)==96
    core_pairs = list(zip(cores[::2],cores[1::2],strict=True))
    out.mkdir(parents=True,exist_ok=False)
    registration = out/'registration.json'
    pref = IO.read(calibration)
    IO.write(registration,IO.clean(dict(schema='v92_registered_frozen_native_dense_comparison',
        lock_sha256=IO.sha(lock),anchor_summary_sha256=IO.sha(eligibility/'summary.json'),
        arm_calibration= pref['calibration'],source_calibration_registration_sha256=IO.sha(calibration),
        core_pairs=core_pairs,inputs=receipts,arms=ARMS,channel=CHANNEL,candidate_cap=24,transport_ms=200,
        start_utc=datetime.now(timezone.utc).isoformat(),clock=trial.protocol.treatment.CONTROL.PAIRED.CLOCK,
        sources={p:IO.sha(ROOT/p) for p in (*trial.protocol.SOURCES,'experiments/run_structural_panel_v77.py',
                 'experiments/audit_frozen_topology_v76.py','experiments/run_native_holdout_pairs_v92.py')},
        selection='All 96 starts frozen via layout only, independent of offline or timed bank eligibility.')))
    specs = [(jobs[i::len(core_pairs)],CHANNEL,out,caller,search) for i,(caller,search) in enumerate(core_pairs)]
    with ProcessPoolExecutor(max_workers=len(specs)) as pool:
        rows = sorted((r for group in pool.map(trial.run_block,specs) for r in group),
                      key=lambda r:(r['geometry'],r['mode']))
    assert len(rows)==96
    raw = out/'raw_summary.json'
    IO.write(raw,IO.clean(dict(registration_sha256=IO.sha(registration),rows=rows)))
    available = {(case['geometry'],mode):(case['world'],cfg,anchor) for _,case,mode,cfg,anchor in jobs}
    with ProcessPoolExecutor(max_workers=len(specs)) as pool:
        checked = list(pool.map(trial.verify,((r,out,*available[r['geometry'],r['mode']]) for r in rows)))
    with patch.object(trial.audit,'ARMS',ARMS):
        metrics = {arm:trial.audit.summarize(checked,arm) for arm in ARMS}
        pairs = trial.audit.paired(checked,20000)
    IO.write(out/'summary.json',IO.clean(dict(schema='v92_frozen_native_dense_results',
        registration_sha256=IO.sha(registration),raw_summary_sha256=IO.sha(raw),arms=ARMS,
        topology_blocks=16,cases=96,episodes=192,independent_replay=True,
        geometry_gate_passed=roster['geometric_gate_passed'],metrics=metrics,paired=pairs,
        timed_activation=trial.activation(checked),branch_traces=[dict(geometry=r['geometry'],mode=r['mode'],
            **r[trial.NATIVE]['branch_ledger']) for r in checked])))


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    for name in ('lock','eligibility','out','calibration'):
        parser.add_argument(f'--{name}',type=Path,required=True)
    parser.add_argument('--cores',type=int,nargs='+',default=[20,21,22,23,24,25])
    args=parser.parse_args()
    assert len(args.cores) in (2,4,6) and len(args.cores)==len(set(args.cores)) and set(args.cores)<=os.sched_getaffinity(0)
    compare(args.lock,args.eligibility,args.out,args.cores,args.calibration)
