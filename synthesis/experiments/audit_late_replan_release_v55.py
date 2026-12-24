"""Check issued suffixes and retained commands against sealed replay rows."""
from __future__ import annotations

from argparse import ArgumentParser
import gzip
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from experiments.extract_recovery_checkpoints_v19 import write
from experiments.verify_reposition_physics_v25 import sha


def episode(folder, stats):
    path = folder/stats['file']
    assert sha(path)==stats['sha256']
    with gzip.open(path,'rt',encoding='utf8') as stream:
        return json.load(stream)


def fresh(ep):
    return ep['decisions'][ep['resume']['inherited_requests']:]


def inspect_folder(folder):
    path = folder/'summary.json'
    source = json.loads(path.read_text(encoding='utf8'))
    receipts = []
    for row in source['rows']:
        new = episode(folder,row['replan_v55'])
        fixed = episode(folder,row['fixed_slot'])
        trial,control = fresh(new),fresh(fixed)
        dt = .1
        first = trial[0]
        for q in trial:
            ledger = q['info'].get('candidate_work')
            if ledger is not None:
                assert ledger['exact_evaluated']+sum(v for k,v in ledger.items() if k.endswith('_charge'))==ledger['total']<=24
        mode = row['mode']
        rebuilt = first['info'].get('late_replan',{})
        result = dict(mode=mode, geometry=row['geometry'],condition=row['condition'],
                      used=rebuilt.get('used',False),retention_count=0,
                      confirmation_fixed=[r['recovered_at'] for r in fixed['recovery_events']],
                      confirmation_rebuilt=[r['recovered_at'] for r in new['recovery_events']])
        for i,q in enumerate(trial):
            kept = q.get('retained_release',{})
            if not kept.get('used'):
                continue
            previous = trial[i-1]
            stamp,prec = q['retained_common'],previous['retained_common']
            assert i>0 and q['committed_steps']==stamp['original_commit']-1
            tick = round(q['release_t']/dt)
            assert tick==kept['actual_tick']<=prec['certified_extra_tick']
            assert tick<stamp['split_tick']
            assert q['release_mask']&stamp['request_mask']==q['release_mask']>0
            expected_index = tick-round(previous['release_t']/dt)
            np.testing.assert_allclose(q['release_state'],previous['execution_states'][expected_index],atol=1.e-9,rtol=0.)
            assert q['applied_template']==q['template_states'][1:]
            result['retention_count'] += 1
        if rebuilt.get('used'):
            certified = rebuilt['attempts'][-1]
            target = certified['split_s']
            origin = round(first['release_t']/dt)
            fork, = [q for q in trial if q['release_t']==target]
            actual_tick = round(fork['release_t']/dt)
            request_tick = round(fork['t']/dt)
            candidate_id = certified['assignments'][str(mode)]
            expected = certified['paths'][candidate_id][actual_tick-origin:]
            assert certified['request_split_s']==fork['t'] and fork['mask']==1<<mode
            assert new['sensors'][request_tick-1]['mask_after']==fork['mask']
            assert fork['info']['early_window']['active_rows']==[candidate_id]
            assert fork['info']['early_window']['stage']=='suffix'
            assert first['release_state']==certified['paths'][0][0]
            assert [q['t'] for q in trial]==[q['t'] for q in control]
            np.testing.assert_allclose(fork['execution_states'][:len(expected)],expected,atol=1.e-9,rtol=0.)
            result.update(first_release_s=first['release_t'],first_total_ms=first['external_total_ms'],
                          branch_request_s=fork['t'],branch_release_s=fork['release_t'],
                          branch_support=fork['mask'],branch_row=candidate_id)
        receipts.append(result)
    return dict(source_summary_sha256=sha(path),checked_trials=len(receipts),
                checked_executed_rebuilds=sum(r['used'] for r in receipts),
                checked_retained_slips=sum(r['retention_count'] for r in receipts),rows=receipts)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('folders',type=Path,nargs='+')
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    evidence = {f.name:inspect_folder(f) for f in args.folders}
    write(args.out,dict(schema='v55_rebuild_observation_release_audit',source_sha256=sha(__file__),folders=evidence))
    for name,result in evidence.items():
        print(name,{k:v for k,v in result.items() if k!='rows'})
