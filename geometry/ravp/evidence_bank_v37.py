"""Road-relative candidates for getting an informative observation before a fork."""
from __future__ import annotations

import numpy as np

from ravp.bridged_windows_v27 import staged_paths
from ravp.natural_window_bank_fast_v35 import _native_splits, build_bank as baseline
from ravp.natural_window_bank_v35 import _unit


def _evidence_program(world, state, times, pending, modes, cfg, dyn, budget):
    if budget < 3 or len(modes) < 2 or not len(world.static):
        return [], [], None
    target, bus = world.predict(times)
    supported = target[:, modes, :2]
    encoded = np.round(supported / .25).astype(int)
    different = np.flatnonzero(np.any(encoded != encoded[:, :1], axis=(1, 2)))
    if not len(different):
        return [], [], None
    fork = different[0]
    wait = len(pending) - 1
    cycle = wait + round(cfg.prefix_s / dyn.dt)
    earliest_release = ((fork + wait + cycle - 1) // cycle) * cycle
    # Use when a few common control blocks remain before the geometry can
    # physically distinguish these hypotheses.
    if not 3*cycle <= earliest_release <= 6*cycle or earliest_release >= len(times)-cfg.reid_frames:
        return [], [], None
    target_start, _ = world.predict(np.array([0., .8]))
    road = _unit(np.average(target_start[1, modes, :2] - target_start[0, modes, :2], axis=0,
                            weights=world.weights[modes]))
    normal = np.array([-road[1], road[0]])
    outward_sign = np.sign((world.initial[:2] - target_start[0, modes[0], :2]) @ normal)
    outward = normal * (outward_sign if outward_sign else 1.)
    # This family targets an active moving obstruction in a shared traffic
    # situation, measured along the lateral axis of the incoming road.
    if not bus.shape[-2] or not np.array_equal(bus[:, modes], np.repeat(bus[:, modes[:1]],len(modes),axis=1)):
        return [], [], None
    check = slice(max(0,fork-cycle),min(len(times),fork+cycle+1))
    average = np.average(supported,axis=1,weights=world.weights[modes])
    centres = bus[check,modes[0],:,:2]
    offset = (centres - average[check,None]) @ outward
    shift = (centres[-1] - centres[0]) @ outward
    if not np.any((np.min(abs(offset),axis=0) < world.bus_half[:,1]+1.) & (abs(shift) > .3)):
        return [], [], None

    approach = dyn.vmax * (.8*road - outward/3.)
    follow = .5*dyn.vmax*road
    program = staged_paths(state,average,dyn,[earliest_release+1],[[approach,follow]])[0]
    split,groups,_ = _native_splits(world,program[None],times,pending,modes,cfg,dyn)[0]
    result = [program]
    names = ['evidence_road_approach']
    if split is None or budget < 1+len(groups):
        return result,names,None
    for group in groups:
        lookahead = np.average(target[split:,group,:2],axis=1,weights=world.weights[group])
        lateral = (lookahead[min(cycle,len(lookahead)-1)] - lookahead[0]) @ outward
        intent = dyn.vmax * (road/3. + outward/12.) if lateral < -.2 else follow
        child = staged_paths(program[split],lookahead,dyn,[],[[intent]])[0]
        result.append(np.vstack((program[:split],child)))
        names.append('evidence_window_suffix')
    return result,names,dict(rows=list(range(len(result))),groups=groups,release_step=split)


def build_bank(world, state, times, pending, modes, cfg, dyn, max_paths):
    """Use the same physical candidate quota for ordinary and evidence paths."""
    times = np.asarray(times)
    if max_paths < 4:
        return baseline(world,state,times,pending,modes,cfg,dyn,max_paths)
    evidence,names,block = _evidence_program(world,np.asarray(state),times,np.asarray(pending),
                                            list(modes),cfg,dyn,max_paths)
    paths,blocks,meta = baseline(world,state,times,pending,modes,cfg,dyn,max_paths-len(evidence))
    if not evidence:
        return paths,blocks,meta
    root = len(paths)
    meta['roots'].append(root)
    meta['candidate_labels'].extend(names)
    if block is not None:
        block['rows'] = [root+i for i in block['rows']]
        blocks.append(block)
    return np.concatenate((paths,evidence)),blocks,meta
