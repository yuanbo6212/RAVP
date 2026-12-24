"""Keep one certified common sample available across a late command release."""
from __future__ import annotations

import numpy as np


def stage_common(planner,info,template,contract,base_tick,reserved,request_mask):
    """Prepare one additional verified sample without extending the commit."""
    early = info.get("early_window",{})
    if template is None or contract is None or not early.get("issued") or early["stage"] not in ("initial","common"):
        return template,None
    tail = np.asarray(template)
    cut = contract["origin"]+contract["cut"]
    offset = base_tick-contract["origin"]
    if offset<0 or base_tick>=cut:
        return tail,None
    worlds = set(planner._worlds(request_mask))
    if not worlds.issubset(contract["rows"]):
        return tail,None
    shared = contract["bank"][contract["root"],offset:contract["cut"]+1]
    if len(tail)>len(shared) or not np.allclose(tail,shared[:len(tail)],atol=1e-9,rtol=0.):
        return tail,None
    # A command can carry the extra sample even when the commit has to remain
    # at the original request boundary.
    commit = min(round(planner.c.prefix_s/planner.d.dt),max(0,len(tail)-1-reserved))
    count = commit+reserved+2
    if len(shared)<count:
        return tail,None
    ledger = info["candidate_work"]
    if ledger["total"]>=ledger["cap"]:
        return tail,None
    padded = tail if len(tail)>=count else np.concatenate((tail,shared[len(tail):count]))
    ledger["retained_common_charge"] = 1
    ledger["total"] += 1
    return padded,dict(base_tick=base_tick,split_tick=cut,certified_extra_tick=base_tick+count-1,
                       request_mask=request_mask,original_commit=commit,
                       original_rows=len(tail),prepared_rows=len(padded),extra_samples_added=len(padded)-len(tail))


def release_common(planner,decision,actual,tick,mask):
    """Trim a planned prefix only after matching realized state and support."""
    template = np.asarray(decision["template_states"],float)
    sealed = decision.get("retained_common")
    if sealed is None:
        return template
    elapsed = tick-sealed["base_tick"]
    if elapsed==0:
        decision["retained_commit_cap"] = sealed["original_commit"]
        return template
    result = dict(used=False,elapsed_ticks=elapsed,realized_mask=mask,actual_tick=tick)
    decision["retained_release"] = result
    live = planner._early_contract
    if elapsed!=1 or tick>=sealed["split_tick"]:
        result["reason"] = "outside_certified_trim"
    elif live is None or live["origin"]+live["cut"]!=sealed["split_tick"]:
        result["reason"] = "missing_shared_contract"
    elif not mask or mask&sealed["request_mask"]!=mask or not set(planner._worlds(mask)).issubset(live["rows"]):
        result["reason"] = "unsupported_observation"
    elif not np.allclose(template[elapsed],actual,atol=1.e-9,rtol=0.):
        result["reason"] = "state_mismatch"
    else:
        decision["retained_commit_cap"] = max(0,sealed["original_commit"]-elapsed)
        result.update(used=True,reason="verified_common_state",committed_after_trim=decision["retained_commit_cap"])
        return template[elapsed:]
    return template[:sealed["original_rows"]]
