"""Offline finite-search latest-intervention diagnostic on four fixed V20 cases.

Original commands and observations are retained through each actual source
release. A shared open-loop acceleration path then replaces the response.
The source snapshot mask, not its later release mask, defines the support.
The optional oracle scope is explicitly a physical reference. Source future
event times constrain the diagnostic goal only; no future measured observation
is provided to the searched motion or body-yaw law.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.reachability_reloss_v20 import (world_from, controls, advance_batch,
    coast_prediction_misses, clearance_slack)
from experiments.verify_execution_delay_v12 import (pending_reference, same, sha,
    dynamics_reference, chord_clearance_reference)
from experiments import verify_windows_v2 as scalar
from experiments import verify_windows_v4 as cubic
from ravp.windows_v2 import safe_segments
from ravp.planner_v2 import Tracking, Config

CASES = [('development','static_corner_1023',1),
         ('development','mixed_gate_1023',1),
         ('heldout','mixed_gate_1025',1), ('heldout','hard_1025',0)]

def read(p): return json.loads(Path(p).read_text(encoding='utf8'))
def clean(v):
    if isinstance(v,np.ndarray): return clean(v.tolist())
    if isinstance(v,dict): return {k:clean(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)): return [clean(x) for x in v]
    if isinstance(v,np.generic): return clean(v.item())
    if isinstance(v,float) and not math.isfinite(v): return None
    return v

FIELDS=('misses','first_miss','lost','deadline','reid_run','failed','events','first_recovered')
def initial_tasks(source,q,modes,meta):
    """Replay only known old pending controls; task states differ by hypothesis."""
    dt=.1; cfg=Config()
    prior=[s for s in source['sensors'] if s['t']<=q['t']+1e-8]
    prior_events=[e for e in source['recovery_events'] if e['trigger']<=q['t']+1e-8]
    prior_recovered=[e['recovered_at'] for e in prior_events if e['recovered_at'] is not None
                     and e['recovered_at']<=q['t']+1e-8]
    tasks=[Tracking(**q['tracking']) for _ in modes]
    first=np.full(len(modes),min(prior_recovered) if prior_recovered else np.inf)
    event_count=np.full(len(modes),len(prior_events),int)
    wait=pending_reference(np.asarray(q['pending_buffer']),round(q['pending_start_t']/dt),
        round(q['t']/dt),q['wait_steps'],dt)
    same(wait,q['waiting_states'],'Source pending controls from causal buffer')
    same(wait[-1],q['release_state'],'Immutable source physical release state')
    for j in range(1,len(wait)):
        now=q['t']+j*dt; target,bus,_=scalar.predict_world_scalar(meta,now)
        for k,mode in enumerate(modes):
            before=tasks[k].lost
            det=scalar.visible_scalar(wait[j],target[mode],meta['static'],[bus[mode]],meta['bus_half'],meta['altitude'])
            tasks[k].update(det,now,cfg)
            event_count[k]+=tasks[k].lost and not before
            if tasks[k].recovered:
                first[k]=min(first[k],now);tasks[k]=Tracking()
    values={name:np.array([[getattr(task,name) if getattr(task,name) is not None else np.nan
        for task in tasks]]) for name in FIELDS[:6]}
    values.update(events=event_count[None],first_recovered=first[None])
    return values,wait

def update_tasks(task,det,now):
    task={k:v.copy() for k,v in task.items()}
    active=~task['failed']; oldlost=task['lost'].copy()
    normal=active&~oldlost
    task['first_miss']=np.where(normal&det,np.nan,task['first_miss'])
    task['first_miss']=np.where(normal&~det&np.isnan(task['first_miss']),now,task['first_miss'])
    task['misses']=np.where(normal,np.where(det,0,task['misses']+1),task['misses'])
    trigger=normal&(task['misses']>=3)
    task['lost']|=trigger;task['events']+=trigger
    task['deadline']=np.where(trigger,task['first_miss']+4.,task['deadline'])
    task['reid_run']=np.where(trigger,0,task['reid_run'])
    task['reid_run']=np.where(active&oldlost,np.where(det,task['reid_run']+1,0),task['reid_run'])
    recovered=active&oldlost&(task['reid_run']>=2)&(now<=task['deadline']+1e-8)
    task['first_recovered']=np.where(recovered,np.minimum(task['first_recovered'],now),task['first_recovered'])
    task['failed']|=active&~recovered&np.isfinite(task['deadline'])&(now>task['deadline']+1e-8)
    for name,zero in [('misses',0),('first_miss',np.nan),('lost',False),('deadline',np.nan),('reid_run',0)]:
        task[name]=np.where(recovered,zero,task[name])
    return task

def subset(task,ids):return {k:v[ids] for k,v in task.items()}

def search(state,start_t,initial,world,mask,*,strict_before=None,width=384,phase_steps=2,
           directions=16,preview_weight=.5,guide_weight=0.,not_before=None,guide_times=None):
    dt=.1;modes=np.flatnonzero([mask&(1<<k) for k in range(6)])
    weights=world.weights*np.array([bool(mask&(1<<k)) for k in range(6)]);weights/=weights.sum()
    bank=controls(directions); paths=np.asarray(state)[None,None]
    guides=[]
    if guide_weight:
        from scipy.spatial import cKDTree
        # Finite forecast geometry guide only; it cannot certify reachability.
        gx,gy=np.meshgrid(np.arange(-14.,24.01,.4),np.arange(-18.,20.01,.4))
        grid=np.column_stack((gx.ravel(),gy.ravel(),np.zeros(gx.size),np.zeros(gx.size),np.zeros(gx.size)))
        guide_clock=np.asarray(guide_times) if guide_times else np.arange(math.ceil((start_t+.5)*2)/2,10.01,.5)
        for gt in guide_clock:
            target,bus=world.predict(np.array([gt]));mean=np.einsum('kd,k->d',target[0,:,:2],weights)
            grid[:,4]=np.arctan2(mean[1]-grid[:,1],mean[0]-grid[:,0])
            visible=world.camera(grid[:,None],target[0,modes][None],bus[0,modes][None]).all(axis=1)
            if visible.any():guides.append((float(gt),cKDTree(grid[visible,:2])))
    task={k:v.copy() for k,v in initial.items()}
    if task['failed'].any() or (task['events']>1).any():return None,{'immutable_prior_secondary_or_failure':True}
    actions=np.empty((1,0,2));energy=np.zeros(1);length=np.zeros(1);missed=np.zeros((1,len(modes)))
    now=start_t;work={'phases':0,'poses':0,'frontier':[]}
    while now<10.-1e-8:
        steps=min(phase_steps,round((10-now)/dt));ids=np.repeat(np.arange(len(paths)),len(bank))
        acc=np.tile(bank,(len(paths),1));times=now+np.arange(steps+1)*dt
        segment=advance_batch(paths[ids,-1],acc,times,world,weights,dt)
        work['phases']+=len(ids)
        valid=np.linalg.norm(segment[:,:,2:4],axis=2).max(axis=1)<=3.+1e-9
        ids,acc,segment=ids[valid],acc[valid],segment[valid]
        if not len(ids):return None,work
        target,bus=world.predict(times)
        valid=safe_segments(segment[:,None],bus[:,modes].transpose(1,0,2,3)[None],world.static,
            world.bus_half,altitude=world.altitude,margin=.35+(1.5+world.bus_amax)*dt**2/8).all(axis=1)
        ids,acc,segment=ids[valid],acc[valid],segment[valid]
        if not len(ids):return None,work
        det=world.camera(segment[:,1:,None],target[None,1:,modes],bus[None,1:,modes]);work['poses']+=det.size
        nexttask=subset(task,ids);valid=np.ones(len(ids),bool);nextmissed=missed[ids].copy()
        for j in range(steps):
            nexttask=update_tasks(nexttask,det[:,j],float(times[j+1]));nextmissed+=~det[:,j]
            valid &= ~nexttask['failed'].any(axis=1)&(nexttask['events']<=1).all(axis=1)
            if not_before is not None:
                valid &= (nexttask['first_recovered']>=not_before-1e-8).all(axis=1)
            if strict_before is not None and times[j+1]>=strict_before-1e-8:
                valid &= ((nexttask['events']==0)|(nexttask['first_recovered']<=strict_before+1e-8)).all(axis=1)
        work['frontier'].append({'t':float(times[-1]),'safe':len(ids),'task_valid':int(valid.sum()),
            'xy_min':segment[:,-1,:2].min(axis=0).tolist(),'xy_max':segment[:,-1,:2].max(axis=0).tolist()})
        ids,acc,segment=ids[valid],acc[valid],segment[valid]
        nexttask=subset(nexttask,valid);nextmissed=nextmissed[valid]
        if not len(ids):return None,work
        newenergy=energy[ids]+np.square(acc).sum(axis=1)*steps*dt
        newlength=length[ids]+np.linalg.norm(np.diff(segment[:,:,:2],axis=1),axis=2).sum(axis=1)
        future=coast_prediction_misses(segment[:,-1],float(times[-1]),world,modes,weights,dt,(.4,.8,1.2))
        # Prediction-only heuristic, shared across all currently supported modes.
        unresolved=nexttask['lost']@weights[modes]
        score=nextmissed@weights[modes]+preview_weight*future+.25*unresolved+.001*newlength+.0001*newenergy
        if guides:
            lower=[]
            for gt,tree in guides:
                rem=gt-float(times[-1])
                if rem<.2:continue
                ballistic=segment[:,-1,:2]+rem*segment[:,-1,2:4]
                distance=tree.query(ballistic)[0]
                lower.append(2*distance/(rem*rem+1.))
            if lower:score+=guide_weight*np.max(lower,axis=0)
        order=np.lexsort((np.arange(len(ids)),score));last=segment[order,-1]
        bins=np.column_stack((np.rint(last[:,:2]/.16),np.rint(last[:,2:4]/.22),np.rint(last[:,4]/.15),
            nexttask['misses'][order],nexttask['reid_run'][order],nexttask['events'][order],nexttask['lost'][order])).astype(int)
        _,unique=np.unique(bins,axis=0,return_index=True);sel=order[np.sort(unique)[:width]]
        paths=np.concatenate((paths[ids[sel]],segment[sel,1:]),axis=1)
        actions=np.concatenate((actions[ids[sel]],acc[sel,None]),axis=1)
        task=subset(nexttask,sel);missed=nextmissed[sel];energy=newenergy[sel];length=newlength[sel]
        now=float(times[-1])
    good=np.flatnonzero((~task['lost']).all(axis=1)&(task['misses']==0).all(axis=1))
    if not len(good):return None,work
    i=min(good,key=lambda i:(float(missed[i]@weights[modes]),float(length[i]),float(energy[i])))
    return {'states':paths[i],'phase_acceleration':actions[i],'task':{k:v[i] for k,v in task.items()},
        'missed_samples':missed[i],'path_m':float(length[i]),'energy':float(energy[i])},work

def verify(witness,initial,start_t,mask,meta,world):
    states=np.asarray(witness['states']);modes=np.flatnonzero([mask&(1<<k) for k in range(6)])
    cfg=Config();tracking=[];events=[]
    for k in range(len(modes)):
        fields={name:initial[name][0,k].item() for name in FIELDS[:6]}
        for name in ('first_miss','deadline'):
            if math.isnan(fields[name]):fields[name]=None
        tracking.append(Tracking(**fields));events.append(int(initial['events'][0,k]))
    first=np.asarray(initial['first_recovered'][0]).copy();detections=[];eventlist=[]
    weights=world.weights*np.array([bool(mask&(1<<k)) for k in range(6)]);weights/=weights.sum()
    for j in range(1,len(states)):
        now=round(start_t+j*.1,10);target,bus,_=scalar.predict_world_scalar(meta,now)
        mean=np.asarray(target)[:,:2].T@weights;delta=mean-states[j,:2];yaw=states[j-1,4]
        if np.linalg.norm(delta)>=1e-12:
            diff=math.atan2(math.sin(math.atan2(delta[1],delta[0])-yaw),math.cos(math.atan2(delta[1],delta[0])-yaw))
            yaw+=np.clip(diff,-.95*math.pi/3*.1,.95*math.pi/3*.1)
        same(states[j,4],yaw,'Frozen rate-limited yaw independently recomputed')
        row=[]
        for k,mode in enumerate(modes):
            detection=scalar.visible_scalar(states[j],target[mode],meta['static'],[bus[mode]],meta['bus_half'],meta['altitude'])
            row.append(detection);old=tracking[k].lost;tracking[k].update(detection,now,cfg)
            if tracking[k].lost and not old:events[k]+=1;eventlist.append({'mode':int(mode),'kind':'loss','t':now,'first_miss':tracking[k].first_miss,'deadline':tracking[k].deadline})
            if tracking[k].recovered:
                first[k]=min(first[k],now);eventlist.append({'mode':int(mode),'kind':'recovery','t':now,'deadline':tracking[k].deadline});tracking[k]=Tracking()
            assert not tracking[k].failed and events[k]<=1
            assert chord_clearance_reference(meta,{'margin':.35},states[j-1],states[j],now-.1,now,int(mode))
        assert dynamics_reference(states[j-1],states[j],.1)['valid']
        cubic.audit_committed_cubic_safety(meta,{'margin':.35},states[j-1],states[j],now-.1,now,mask)
        detections.append(row)
    assert all(not t.lost and not t.failed and t.misses==0 for t in tracking)
    for k,t in enumerate(tracking):
        assert events[k]==witness['task']['events'][k]
        same(first[k],witness['task']['first_recovered'][k],'Independent first recovery')
    return {'passed':True,'modes':modes.tolist(),'first_recovered_at':first,'loss_count':events,
        'events':eventlist,'detections':detections,'swept_clearance_extra_m':clearance_slack(states,start_t+np.arange(len(states))*.1,world,mask),
        'speed_slack_mps':3.-np.linalg.norm(states[:,2:4],axis=1).max()}

def run(args):
    rows=[];out=Path(args.out);out.parent.mkdir(parents=True,exist_ok=True)
    for split,gid,mode in CASES:
        if args.case and args.case not in gid:continue
        path=ROOT/'results/connector_loop_v18_server'/split/gid/f'dense_d200_mode{mode}.json'
        source=read(path);meta=read(path.parent/'world.json');world=world_from(meta)
        first=source['recovery_events'][0];second=source['recovery_events'][1]
        decisions=[q for q in source['decisions'] if q['release_t']<second['trigger']+1e-8]
        if args.release is not None:decisions=[q for q in decisions if abs(q['release_t']-args.release)<1e-7]
        decisions=decisions[::-1]
        for q in decisions:
            if q['release_t']<args.min_release:continue
            scope=args.scope;mask=q['mask'] if scope=='shared_support' else 1<<mode
            modes=np.flatnonzero([mask&(1<<k) for k in range(6)])
            initial,waiting=initial_tasks(source,q,modes,meta)
            started=time.perf_counter()
            witness,work=search(q['release_state'],q['release_t'],initial,world,mask,
                strict_before=first['recovered_at'] if args.goal=='preserve_first_reid' else None,
                width=args.width,phase_steps=args.phase_steps,preview_weight=args.preview_weight,
                guide_weight=args.guide_weight,not_before=args.not_before,guide_times=args.guide_times)
            row={'split':split,'geometry':gid,'actual_mode':mode,'source_file':str(path.relative_to(ROOT)),
                'source_sha256':sha(path),'source_first_event':first,'source_second_event':second,
                'snapshot_t':q['t'],'release_t':q['release_t'],'snapshot_mask':q['mask'],'search_mask':mask,
                'source_release_mask_reference_only':q['release_mask'],'release_state':q['release_state'],
                'goal':args.goal,'scope':scope,'finite_library':{'directions':16,'amplitudes':[0,.75,1.5],
                    'phase_steps':args.phase_steps,'beam_width':args.width,'preview_weight':args.preview_weight,
                    'guide_weight':args.guide_weight,'guide_grid_m':.4,'guide_times':args.guide_times,
                    'first_reid_not_before':args.not_before},
                'initial_tasks':initial,'found':witness is not None,'work':work,'seconds':time.perf_counter()-started}
            if witness is not None:
                row['witness']=witness;row['independent']=verify(witness,initial,q['release_t'],mask,meta,world)
                actual_k=list(modes).index(mode);fr=float(witness['task']['first_recovered'][actual_k])
                row['actual_classification']='prevention' if witness['task']['events'][actual_k]==0 else (
                    'first_reid_preserved' if fr<=first['recovered_at']+1e-8 else 'first_reid_shifted')
                row['actual_first_reid_before_source_second_miss']=bool(fr<=second['first_miss']+1e-8)
                row['actual_first_reid_before_source_first_deadline']=bool(fr<=first['deadline']+1e-8)
                first_loss=[e['first_miss'] for e in row['independent']['events']
                    if e['mode']==mode and e['kind']=='loss']
                if initial['events'][0,actual_k]>0 and np.isfinite(initial['first_miss'][0,actual_k]):
                    first_loss.append(float(initial['first_miss'][0,actual_k]))
                own_first=min(first_loss) if first_loss else None
                row['actual_first_loss_origin']=own_first
                row['post_first_reid_exposure_s']=max(0.,10.-fr) if math.isfinite(fr) else None
                if own_first is not None and own_first>first['first_miss']+1e-8:
                    row['actual_classification']='early_loss_avoided_later_first_loss'
            rows.append(row)
            result={'schema':'offline_latest_intervention_v21','not_online_performance':True,
                'scope_note':'Finite open-loop motion search; oracle_mode knows actual future mode. No-path is not global infeasibility.',
                'rows':rows,'script_sha256':sha(Path(__file__))}
            out.write_text(json.dumps(clean(result),ensure_ascii=False,indent=2),encoding='utf8')
            print(gid,q['release_t'],scope,args.goal,'FOUND' if witness else 'not_found',f'{row["seconds"]:.2f}s',flush=True)
            if witness is not None and not args.all_releases:break
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='results/latest_intervention_v21.json')
    p.add_argument('--case');p.add_argument('--release',type=float);p.add_argument('--min-release',type=float,default=1.5)
    p.add_argument('--scope',choices=['shared_support','oracle_mode'],default='shared_support')
    p.add_argument('--goal',choices=['preserve_first_reid','allow_shifted_first_reid'],default='preserve_first_reid')
    p.add_argument('--width',type=int,default=384);p.add_argument('--phase-steps',type=int,default=2)
    p.add_argument('--preview-weight',type=float,default=.5);p.add_argument('--all-releases',action='store_true')
    p.add_argument('--guide-weight',type=float,default=0.)
    p.add_argument('--not-before',type=float)
    p.add_argument('--guide-times',type=float,nargs='+')
    run(p.parse_args())
