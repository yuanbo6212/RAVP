"""Locate residual ambiguity at the physically reachable archived branch."""
from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from experiments.audit_late_replan_release_v55 import episode, fresh
from experiments.extract_recovery_checkpoints_v19 import write
from experiments.probe_release_slack_v56 import verify_intervals
from experiments.replay_branch_observations_v59 import boundary
from experiments.verify_reposition_physics_v25 import chamber,clean,read,sha


def input_worlds(folders):
    contexts = {}
    for folder in folders:
        plan = read(folder/'plan.json')
        for entry in plan['checkpoints']:
            name = entry['geometry_id']
            if name not in contexts and name in ('hard_5612','hard_5613'):
                path = folder/entry['world_file']
                assert sha(path)==entry['world_sha256']
                contexts[name] = read(path),plan['config']
    return contexts


def record(failure,trial,original,meta,cfg):
    _,policy = boundary(original,cfg)
    stage = fresh(trial)[0]
    dt = cfg['dt']
    origin = policy['origin']
    cut = round(stage['release_t']/dt)-origin
    release_mask = stage['release_mask']
    modes = [m for m in range(6) if release_mask&(1<<m)]
    selected = policy['rows'][failure['mode']]
    paths = policy['bank'][:,cut:]
    at_release = np.asarray(stage['release_state'])
    ticks = (round(stage['release_t']/dt)+np.arange(paths.shape[1]))*dt
    options = {}
    confirmation = None
    probe = stage.get('onboard_release',{})
    assert not probe.get('applied') and probe['reason']=='no_shared_valid_row'
    for index,path in enumerate(paths):
        choices = []
        if not np.allclose(path[0],at_release,atol=1.e-8,rtol=0.):
            options[index] = choices
            continue
        for mode in modes:
            task = stage['release_tracking'] if mode==failure['mode'] else stage['planned_mode_tracking'][mode]
            try:
                verify_intervals(path,ticks,meta,cfg,1<<mode)
                seen,loss,events,state,prior = chamber(meta,cfg,path,ticks[0],mode,task=task)
            except AssertionError:
                continue
            qualifies = (len(events)==len(loss)+int(prior)<=1 and seen[-1][1] and
                         not any(state[k] for k in ('misses','lost','failed')))
            if qualifies:
                choices.append(mode)
                if index==selected and mode==failure['mode'] and events:
                    confirmation = round(events[0]['recovered_at'],3)
        options[index] = choices
    assert failure['mode'] in options[selected]
    assert not any(sorted(v)==modes for v in options.values())
    return dict(geometry=failure['geometry'],mode=failure['mode'],source_condition=failure['source_condition'],
                channel=failure['channel'],request_mask=stage['mask'],release_mask=release_mask,
                release_s=stage['release_t'],late_realized_resolution=failure['release_selection']['first_singleton_s'],
                available_modes=modes,validated_modes_by_archived_row=options,valid_true_row=selected,
                true_row_confirmation_s=confirmation,common_qualified_row=False)


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('folders',nargs=2,type=Path)
    p.add_argument('--original',type=Path,required=True)
    p.add_argument('--trials',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args = p.parse_args()
    roots = input_worlds(args.folders)
    source = read(args.original/'summary.json')
    index = {(r['geometry'],r['mode'],r['condition']):r for r in source['rows']}
    trial = read(args.trials/'summary.json')
    keep = {'tolerant_clean','false_negative_6p8'}
    evidence = []
    for r in trial['rows']:
        if r['channel'] not in keep or r['release_selection']['success']:
            continue
        key = (r['geometry'],r['mode'],r['source_condition'])
        original = episode(args.original,index[key]['staggered_v58'])
        result = episode(args.trials,r['release_selection'])
        evidence.append(record(r,result,original,*roots[key[0]]))
    assert len(evidence)==12
    write(args.out,clean(dict(schema='v59_counterfactual_fixed_recorded_branch_reachability',
        program_sha256=sha(__file__),source_sha256=sha(args.trials/'summary.json'),
        scope='Offline scalar audit of all archived rows at the measured branch pose. True mode only labels a diagnostic row, '
              'never influences live control. This tests the stored bank, not all dynamically feasible future controls.',rows=evidence)))
    print([(r['channel'],r['mode'],r['release_mask'],r['true_row_confirmation_s']) for r in evidence])
