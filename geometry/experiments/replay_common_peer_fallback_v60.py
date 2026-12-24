"""Test a common motion and camera fallback when two target routes remain possible."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import gzip
import json
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from experiments import replay_branch_observations_v59 as sensor_replay
from experiments.audit_late_replan_release_v55 import episode, fresh
from experiments.extract_recovery_checkpoints_v19 import write
from experiments.probe_peer35_common_v60 import PEERS, audit_path, common_path
from experiments.verify_reposition_physics_v25 import clean, read, sha
from ravp.planner_early_window_v39 import TAIL
from ravp.planner_natural_window_v35 import task_risk


ARMS=('archived','common_peer35')
PAIR_MASK=sum(1<<m for m in PEERS)


def extend_planner(contract):
    Base=sensor_replay.planner_type('release_selection',contract)

    class CommonPairPlanner(Base):
        def decide(self,method,t,state,mask,status):
            self._common_peer=None
            total_budget=self.work_quota
            tree=self._early_contract
            count=0
            tick=round(t/self.d.dt)
            if (tree is not None and 'events' in tree and tick==tree['events']['early_release']
                    and mask&PAIR_MASK==PAIR_MASK and total_budget>=5):
                start=perf_counter()
                index=tick-tree['origin']
                bank=tree['bank'][:,index:]
                rows=tree['rows']
                if all(m in rows for m in PEERS) and np.allclose(bank[[rows[m] for m in PEERS],0],state,
                                                                 atol=1.e-8,rtol=0.):
                    clock=(tick+np.arange(bank.shape[1]))*self.d.dt
                    target,_=self.w.predict(clock)
                    mixing=(0.,1.)
                    gaze=np.full(len(clock),.5)
                    new=np.asarray([common_path(bank,rows,target,clock,self.d,m,gaze) for m in mixing])
                    safe,visible,profiles=self._check_early(new,clock,list(PEERS))
                    count=len(new)
                    valid=[i for i in range(count) if all(s and v and not task_risk(p)
                             for s,v,p in zip(safe[i],visible[i,-1],profiles[i],strict=True))]
                    if valid:
                        winner=min(valid,key=lambda i:(max(p['first_delay'] for p in profiles[i]),i))
                        self._common_peer=dict(path=new[winner],tick=tick,mask=PAIR_MASK,
                            expected={m:asdict(self.wait_tracking[m]) for m in PEERS},
                            interpolation=mixing[winner],profiles=profiles[winner])
                    self._common_probe=dict(eligible=len(valid),generated=count,
                                            prepare_ms=(perf_counter()-start)*1000)
            self.work_quota -= count
            try:
                rec,info=super().decide(method,t,state,mask,status)
            finally:
                self.work_quota=total_budget
            if count:
                ledger=info['candidate_work']
                ledger.update(cap=total_budget,peer_common_charge=count,total=ledger['total']+count)
                info['peer_common_probe']=self._common_probe
            return rec,info

        def onboard_select(self,decision,state,mask,status):
            ready=getattr(self,'_common_peer',None)
            self._common_peer=None
            template,branch,event=super().onboard_select(decision,state,mask,status)
            if (branch is not None or ready is None or mask!=ready['mask'] or
                    round(decision['release_t']/self.d.dt)!=ready['tick']):
                return template,branch,event
            path=ready['path']
            if (not np.allclose(path[0],state,atol=1.e-8,rtol=0.) or
                    any(s!=asdict(status) for s in ready['expected'].values())):
                return template,branch,dict(applied=False,reason='peer_common_state_or_tracking_mismatch')
            self._early_contract=dict(origin=ready['tick'],cut=0,bank=path[None],root=0,
                                      rows=dict.fromkeys(PEERS,0))
            branch=dict(mask=mask,nominal_branch_mask=mask,tail_id=TAIL+2,anchor=path[-1,:2])
            return path,branch,dict(applied=True,common_peer35=True,release_support=mask,
                reason='shared_pose_and_camera',interpolation=ready['interpolation'],
                path=path,expected_profiles=ready['profiles'])

    return CommonPairPlanner


def audit(raw,reference,meta,cfg,anchor,sensor,contract):
    first=fresh(raw)[0]
    selected=first.get('onboard_release',{})
    if not selected.get('common_peer35'):
        check=sensor_replay.audit(raw,reference,meta,cfg,anchor,sensor,contract)
        return dict(check,common=False)
    path=np.asarray(selected['path'])
    clock=(round(first['release_t']/cfg['dt'])+np.arange(len(path)))*cfg['dt']
    assert first['release_mask']==selected['release_support']==PAIR_MASK
    assert selected['applied'] and first['info']['candidate_work']['peer_common_charge']==2
    np.testing.assert_allclose(path,first['execution_states'],atol=1.e-8,rtol=0.)
    outcomes=audit_path(path,clock,meta,cfg,first['release_tracking'])
    assert all(r['valid'] for r in outcomes)
    assert raw['metrics']['mission_success']
    # The V59 auditor recognizes original bank rows. The new row has its own audit above.
    first['onboard_release']=dict(applied=False,reason=selected['reason'])
    try:
        check=sensor_replay.audit(raw,reference,meta,cfg,anchor,sensor,contract)
    finally:
        first['onboard_release']=selected
    return dict(check,common=True,shared_predictions=outcomes)


def run_case(job):
    seed,parent,source,channels,out=job
    entry,cfg,paths,_=seed
    name,mode=entry['geometry_id'],entry['source_mode']
    meta=read(paths[1])
    initial=episode(parent,source['staggered_v58'])
    anchor,contract=sensor_replay.boundary(initial,cfg)
    rows=[]
    for condition in channels:
        arms=ARMS if mode%2==0 else ARMS[::-1]
        output={}
        for arm in arms:
            sensor=sensor_replay.Sensor(sensor_replay.CHANNELS[condition])
            planner=(extend_planner(contract) if arm=='common_peer35' else
                     sensor_replay.planner_type('release_selection',contract))
            resumer=sensor_replay.sensor_runtime(sensor,planner)
            with patch.object(sensor_replay.runtime,'resume_episode',resumer):
                raw=clean(sensor_replay.execute(sensor_replay.shared_prescreen_v55.build_corridor,meta,cfg,anchor))
            outcomes=audit(raw,initial,meta,cfg,anchor,sensor,contract)
            raw['sensor_delivery']=clean(sensor.log)
            file=out/f'{name}_{mode}_{source["condition"]}_{condition}_{arm}.json.gz'
            with gzip.open(file,'wt',encoding='utf8') as stream:
                json.dump(raw,stream,allow_nan=False,separators=(',',':'))
            output[arm]=dict(outcomes,file=file.name,sha256=sha(file))
        rows.append(dict(geometry=name,mode=mode,history=source['condition'],condition=condition,
                         anchor_source=source['staggered_v58']['sha256'],**output))
    print(name,mode,source['condition'],[(r['condition'],r['archived']['success'],
          r['common_peer35']['success'],r['common_peer35']['common']) for r in rows],flush=True)
    return rows


def summarize(rows,channels):
    stats={}
    for name in channels:
        samples=[row for row in rows if row['condition']==name]
        outcomes=stats[name]={}
        for arm in ARMS:
            collected=[row[arm] for row in samples]
            outcomes[arm]=dict(total=len(collected),completion=sum(x['success'] for x in collected),
                common=sum(x['common'] for x in collected),secondary=sum(x['secondary'] for x in collected),
                safety=sum(bool(x['physical_failure']) for x in collected),
                cubic=sum(len(x['cubic_failures']) for x in collected),
                cut_p95_ms=np.quantile([x['cut_planning_ms'] for x in collected],.95),
                q_peak=max(x['peak_q'] for x in collected))
        outcomes['pairs']={f'{int(a)}->{int(b)}':n for (a,b),n in Counter(
            (x['archived']['success'],x['common_peer35']['success']) for x in samples).items()}
    return stats


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('folders',nargs=2,type=Path)
    cli.add_argument('--reference',required=True,type=Path)
    cli.add_argument('--out',required=True,type=Path)
    cli.add_argument('--channels',nargs='+',choices=sensor_replay.CHANNELS,
                     default=('archived_exact','tolerant_clean','false_negative_6p8'))
    args=cli.parse_args()
    seeds,pins=sensor_replay.source_cases(args.folders,('hard_5612','hard_5613'),
                                           'shared_prescreen_v55','development_v55')
    idx={(r['geometry'],r['mode'],r['condition']):r for r in read(args.reference/'summary.json')['rows']}
    args.out.mkdir(parents=True,exist_ok=False)
    jobs=[(s,args.reference,idx[(s[0]['geometry_id'],s[0]['source_mode'],c)],args.channels,args.out)
          for c in ('natural','two_overruns') for s in seeds]
    with ProcessPoolExecutor(max_workers=2) as executor:
        rows=[row for result in executor.map(run_case,jobs) for row in result]
    stats=summarize(rows,args.channels)
    write(args.out/'summary.json',clean(dict(schema='v60_observed_shared_motion_peer35',
          source_sha256=sha(__file__),shared_path_sha256=sha(ROOT/'experiments/probe_peer35_common_v60.py'),
          scope='Fixed slot from native 6.6 s states; prepare two common candidates at the request, '
          'take a checked row at release only for the measured unresolved support.',pins=pins,
          reference_sha256=sha(args.reference/'summary.json'),summary=stats,rows=rows)))
    print(clean(stats),flush=True)
