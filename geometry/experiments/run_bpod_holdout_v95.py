"""Build and score two BPOD objectives on the 96 frozen V92 roots."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import audit_frozen_topology_v76 as audit
from experiments import run_frozen_topology_v76 as protocol
from experiments.run_recovery_resume_v21 import load_world
from ravp import planner_bpod_v95 as bpod


IO = protocol.IO
MODELS = {'bpod_entropy_q24': bpod.Planner, 'bpod_detection_q24': bpod.DetectionPlanner}
ARMS = tuple(MODELS)
CHANNEL = 'archived_exact'
DEVELOPMENT = (('mixed_structural_7650', 0), ('mixed_structural_7650', 5))
CPP = 'ravp/bpod_kernel_v95.cpp'
SOURCES = tuple(sorted(set((*protocol.SOURCES, CPP, 'ravp/planner_bpod_v95.py', 'ravp/windows_v2.py',
                            'experiments/audit_frozen_topology_v76.py', 'experiments/run_bpod_holdout_v95.py'))))


def check_kernel(world):
    """Validate the compiled detector and recursive covariance on disjoint development geometry."""
    rng = np.random.default_rng(9501)
    states = np.column_stack((rng.uniform(-6., 15., size=(1200, 2)), np.zeros((1200, 2)),
                              rng.uniform(-np.pi, np.pi, 1200)))
    times = rng.uniform(0., 10., len(states))
    targets, buses = world.predict(times)
    mode = np.arange(len(states)) % len(world.weights)
    pick = (np.arange(len(states)), mode)
    targets, buses = targets[pick], buses[pick]
    expected = world.camera(states, targets, buses)
    library = bpod.load_kernel()
    walls, half = bpod.contiguous(world.static), bpod.contiguous(world.bus_half)
    actual = [bool(library.bpod_geometry(x,world.altitude,y,walls,len(walls),z,half,len(half)))
              for x,y,z in zip(states,targets,buses,strict=True)]
    np.testing.assert_array_equal(actual, expected)
    # Every cubature point sees one target and misses the other.
    dt, n = .1, 12
    paths = np.zeros((1,n,5))
    targets = np.repeat(np.array([[[5.,0.,.9],[-5.,0.,.9]]]),n,axis=0)
    walls, half = np.empty((0,2,3)), np.empty((0,3))
    p1, p2, r, q, *_ = bpod.PARAMETERS.values()
    f = np.array([[1.,dt],[0.,1.]])
    process = q*np.array([[dt**3/3.,dt**2/2.],[dt**2/2.,dt]])
    actual = bpod.forecast_risk(paths,targets,np.empty((n,2,0,3)),walls,half,3.,[0.,0.],dt)[0]
    predicted = []
    for pd in (1.,0.):
        p = np.diag([p1,p2])
        entropy = 0.
        for _ in range(1,n):
            p = f @ p @ f.T + process
            p -= pd*np.outer(p[:,0],p[0])/(p[0,0]+r)
            entropy += math.log(np.linalg.det(p))*dt
        predicted.append([entropy,(n-1)*(1.-pd)*dt,2.*np.trace(p)])
    np.testing.assert_allclose(actual,predicted,rtol=0.,atol=1.e-12)
    return dict(camera_checks=len(states), expected_positive=int(expected.sum()),
                exact_camera_matches=len(states), always_seen_and_never_seen_reference=predicted)


def build(out):
    library = out/'bpod_kernel.so'
    compiler = 'g++'
    flags = ['-O3','-std=c++17','-fPIC','-shared']
    subprocess.run([compiler,*flags,str(ROOT/CPP),'-o',str(library)],check=True)
    os.environ['RAVP_BPOD_V95_LIBRARY'] = str(library.resolve())
    return dict(compiler=subprocess.check_output([compiler,'--version'],text=True).splitlines()[0],
                flags=flags, sha256=IO.sha(library))


def inputs(lock_file, anchor_dir, *, smoke):
    lock, roster = IO.read(lock_file), IO.read(anchor_dir/'summary.json')
    assert roster['lock_sha256'] == IO.sha(lock_file)
    receipts = ((r['geometry'],r['mode'],r['source']['anchor_sha256']) for r in roster['rows']) if smoke else (
        (p['geometry'],p['mode'],p['source']['anchor_sha256']) for r in roster['rows'] for p in r['anchor_receipts'])
    expected = {(name,mode):digest for name,mode,digest in receipts}
    cases = {(case['geometry'],mode):case for case in lock['cases'] for mode in case['modes']}
    keys = DEVELOPMENT if smoke else tuple(cases)
    assert lock['config']['horizon_s'] == 6. and (smoke or len(keys) == len(expected) == 96)
    assert len(set(keys)) == len(keys)
    jobs, pins = [],[]
    for key in keys:
        case = cases[key]
        name,mode = key
        path = anchor_dir/'sources'/f'{name}_{mode}_anchor.json'
        assert IO.sha(path)==expected[key]
        anchor = IO.read(path)
        assert anchor['anchor_t']==.8 and anchor['source_mode']==mode
        jobs.append((case,mode,lock['config'],anchor))
        pins.append(dict(geometry=name,mode=mode,anchor_sha256=expected[key],input_sha256=anchor['input_sha256']))
    return jobs,pins


def run_core(spec):
    jobs,out,core = spec
    os.sched_setaffinity(0,{core})
    bpod.load_kernel()
    rows = []
    for index,case,mode,config,anchor in jobs:
        name = case['geometry']
        order = ARMS if index%2==0 else ARMS[::-1]
        row = dict(geometry=name,mode=mode,group=case['group'],channel=CHANNEL,
                   input_sha256=anchor['input_sha256'],caller_core=core,order=order)
        with patch.dict(protocol.controls.MODELS,MODELS):
            for arm in order:
                row[arm] = protocol.run_control(case,mode,config,anchor,out,CHANNEL,arm)
        assert row[ARMS[0]]['first_input_sha256']==row[ARMS[1]]['first_input_sha256']
        IO.write(out/f'{name}_{mode}_summary.json',IO.clean(row))
        rows.append(row)
        print(name,mode,[(arm,row[arm]['success'],round(row[arm]['first_plan_ms'],2)) for arm in ARMS],flush=True)
    return rows


def verify(spec):
    row,folder,arms,case,config,anchor = spec
    with patch.object(audit,'ARMS',arms):
        checked = audit.inspect(row,folder,case['world'],config,anchor)
    if tuple(arms) == ARMS:
        for arm in ARMS:
            raw = audit.read_replay(folder,row[arm])
            requests = IO.boundary.fresh(raw)
            scored = [r['info'] for r in requests if r['info'].get('bpod_selected') is not None]
            assert all(r['objective']==arm.removesuffix('_q24') for r in scored)
            assert scored and all(0.<=r['bpod_selected']['expected_missed_s']<=6.+1.e-8 for r in scored)
            assert all(r['bpod_selected']['final_state_covariance_trace']>0. for r in scored)
            checked[arm]['activation']['scored_belief_plans'] = len(scored)
    return checked


def compare(args):
    new,pins = inputs(args.lock,args.anchors,smoke=args.smoke)
    dev,_ = inputs(args.dev_lock,args.dev_anchors,smoke=True)
    if not args.smoke:
        assert {row[0]['geometry'] for row in new}.isdisjoint(row[0]['geometry'] for row in dev)
    args.out.mkdir(parents=True,exist_ok=False)
    compilation = build(args.out)
    kernel_check = check_kernel(load_world(dev[0][0]['world']))
    old_registry = args.old/'registration.json'
    old_summary = args.old/'summary.json'
    old_raw = args.old/'raw_summary.json'
    previous = IO.read(old_registry)
    old_arms = tuple(previous['arms'])
    if not args.smoke:
        assert previous['lock_sha256']==IO.sha(args.lock)
        assert previous['anchor_summary_sha256']==IO.sha(args.anchors/'summary.json')
        recorded = {(row['geometry'],row['mode']):row['anchor_sha256'] for row in previous['inputs']}
        assert recorded == {(row['geometry'],row['mode']):row['anchor_sha256'] for row in pins}
    registration = args.out/'registration.json'
    IO.write(registration,IO.clean(dict(schema='v95_bpod_q24_frozen_v92_protocol',
        implementation='Gao et al. Sec III Equations 11d and 12, finite candidates and deterministic cubature',
        paper=bpod.PAPER, arm_definition={'bpod_entropy_q24':'J1 integrated expected Gaussian component entropy',
                                         'bpod_detection_q24':'J2 integrated missed probability'},
        parameters=bpod.PARAMETERS, compiled=compilation, kernel_check=kernel_check, platform=platform.platform(),
        horizon_s=6., candidate_cap=24, channel=CHANNEL, clock='200 ms + max(100 ms, actual compute), 0.1 s grid',
        candidate_generator='Shared V19 dense65 connector, Q24 active candidate pool, same visibility pre-order and motion term',
        temporal_updates='Shared live mode mask from observations. Each within-horizon forecast uses the expected '
                         'measurement covariance update. Conditioned component weights remain constant in the horizon.',
        motion={'distance':.01,'acceleration_squared_integral':.002},
        tested_arms=ARMS, archived_comparator_arms=old_arms, cores=args.cores, smoke=args.smoke,
        roster_lock_sha256=IO.sha(args.lock), anchor_summary_sha256=IO.sha(args.anchors/'summary.json'),
        development_lock_sha256=IO.sha(args.dev_lock), development_cases=DEVELOPMENT,
        existing_experiment_hashes={f.name:IO.sha(f) for f in (old_registry,old_summary,old_raw)},
        inputs=pins, start_utc=datetime.now(timezone.utc).isoformat(),
        sources={name:IO.sha(ROOT/name) for name in SOURCES})))
    scheduled = [(i,*job) for i,job in enumerate(new)]
    specs = [(scheduled[i::len(args.cores)],args.out,core) for i,core in enumerate(args.cores)
             if i<len(scheduled)]
    with ProcessPoolExecutor(max_workers=len(specs)) as pool:
        raw = [r for group in pool.map(run_core,specs) for r in group]
    raw.sort(key=lambda r:(r['geometry'],r['mode']))
    assert len(raw)==len(new)
    ledger = args.out/'raw_summary.json'
    IO.write(ledger,IO.clean(dict(registration_sha256=IO.sha(registration),rows=raw)))
    job = {(case['geometry'],mode):(case,config,anchor) for case,mode,config,anchor in new}
    checked_args = [(r,args.out,ARMS,*job[r['geometry'],r['mode']]) for r in raw]
    with ProcessPoolExecutor(max_workers=len(specs)) as pool:
        checked = list(pool.map(verify,checked_args))
    arms = ARMS
    if not args.smoke:
        archived = IO.read(old_raw)
        assert archived['registration_sha256']==IO.sha(old_registry)
        original = {(r['geometry'],r['mode']):r for r in archived['rows']}
        assert set(original)==set(job) and len(original)==96
        for r in raw:
            o = original[r['geometry'],r['mode']]
            assert r['input_sha256']==o['input_sha256']
            assert all(r[ARMS[0]]['first_input_sha256']==o[arm]['first_input_sha256'] for arm in old_arms)
        old_args = [(original[k],args.old,old_arms,*job[k]) for k in original]
        with ProcessPoolExecutor(max_workers=len(specs)) as pool:
            verified = {(r['geometry'],r['mode']):r for r in pool.map(verify,old_args)}
        checked = [dict(r,**{arm:verified[r['geometry'],r['mode']][arm] for arm in old_arms}) for r in checked]
        arms += old_arms
    with patch.object(audit,'ARMS',arms):
        metrics = {arm:audit.summarize(checked,arm) for arm in arms}
        if args.smoke:
            paired = {}
        else:
            with patch.object(audit,'TREATMENT',old_arms[-1]):
                paired = audit.paired(checked,20000)
    verified_path = args.out/'verified.json'
    IO.write(verified_path,IO.clean(dict(registration_sha256=IO.sha(registration),rows=checked)))
    IO.write(args.out/'summary.json',IO.clean(dict(schema='v95_bpod_q24_geometry_outcomes',
        registration_sha256=IO.sha(registration), raw_summary_sha256=IO.sha(ledger),
        verified_sha256=IO.sha(verified_path), arms=arms, roots=len(new),
        full_native_replay=not args.smoke, metrics=metrics, paired_v69_minus_baseline=paired,
        timing_note='Existing V92 timing is archival and from other bound cores. '
                    'Only the two BPOD objectives share this run order and hardware load.')))
    print(metrics,flush=True)


def main():
    cli = ArgumentParser(description=__doc__)
    for key in ('lock','anchors','old','dev-lock','dev-anchors','out'):
        cli.add_argument(f'--{key}',type=Path,required=True)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--cores',nargs='+',type=int,default=[26,27,28,29])
    args = cli.parse_args()
    assert len(set(args.cores))==len(args.cores) and set(args.cores)<=os.sched_getaffinity(0)
    compare(args)


if __name__ == '__main__':
    main()
