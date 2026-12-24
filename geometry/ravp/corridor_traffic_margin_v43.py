"""Reserve lateral traffic-prediction margin at the observation split."""
from __future__ import annotations

from ravp.joint_window_margin_v42 import SPLIT_FLOOR_M, build_corridor as nominal, joint_bank


TRAFFIC_PADDING_M = .02


def build_corridor(world, state, times, pending, modes, cfg, d):
    bank = joint_bank(world,state,times,pending,modes,cfg,d,split_floor_m=SPLIT_FLOOR_M,
                      traffic_padding_m=TRAFFIC_PADDING_M,early_continuity=True,late_continuity=True)
    if bank is not None:
        return bank
    return nominal(world,state,times,pending,modes,cfg,d)
