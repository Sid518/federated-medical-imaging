from collections import OrderedDict
import torch

def fedavg(state_dicts):
    if not state_dicts:
        raise ValueError("state_dicts must not be empty")

    avg_state = OrderedDict()
    for key in state_dicts[0].keys():
        avg_state[key] = torch.stack([sd[key].float() for sd in state_dicts], dim=0).mean(dim=0)
    return avg_state
