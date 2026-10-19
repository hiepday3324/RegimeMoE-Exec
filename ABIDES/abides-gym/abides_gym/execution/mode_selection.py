"""Evaluation policy selection; F/G/A checkpoint storage order is [F, G, A].

This pure module can be tested without importing Gym, Torch or the simulator.
"""
EXPERT_INDEX = {'f': 0, 'g': 1, 'single': 1, 'a': 2}


def select_expert_index(mode, expert_count):
    """Return None for routed MoE, or the corresponding expert index.

    Refuse unknown modes to prevent accidentally presenting G as F or A.
    """
    if expert_count != 3:
        raise ValueError('expected three ordered experts: [F, G, A]')
    if mode == 'moe':
        return None
    if mode not in EXPERT_INDEX:
        raise ValueError('unsupported evaluation mode: {!r}'.format(mode))
    return EXPERT_INDEX[mode]
