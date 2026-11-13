"""Causal, observation-only Strategic20 R1-Total signal contract.

This module has no environment, reward, direction label or history input. It
does not replace MOE.extract_router_signals (R0).
"""
from __future__ import annotations

import copy
import numpy as np
import torch

SCHEMA_ID = 'strategic_r1_total_v1'
FEATURE_NAMES = ('total_mof', 'short_term_price_drift', 'cumulative_price_change')
STD_FLOOR = 1e-6
MARKET = dict(market='strategic', execution_direction='sell', num_lots=20,
              terminal_time=150, time_delta=15, drop_feature=None, forced_direction=None,
              observation_dim=67, action_dim=7, hidden_dim=128)


def signal_schema():
    return dict(schema=SCHEMA_ID, version=1, ordered_signal_names=list(FEATURE_NAMES),
        observation_dim=67, drop_feature=None,
        features=[
            dict(name=FEATURE_NAMES[0], observation_index=63, multiplier=1.,
                 units='native_signed_requested_market_volume_imbalance',
                 definition='Native total MOF of all agents, including execution-agent market submissions.',
                 window='Processed native log prefix, inclusive [t-15,t]; native no-order value=0.'),
            dict(name=FEATURE_NAMES[1], observation_index=66, multiplier=10., units='native_price',
                 definition='Native mid(last log)-mid(bisect_left(log_times,t-15)); t0 includes warm-up.',
                 window='Native log-window; not consecutive decision snapshots.'),
            dict(name=FEATURE_NAMES[2], observation_index=3, multiplier=10., units='native_price',
                 definition='Current mid minus execution-agent reset reference_mid_price after warm-up; raw C0=0.',
                 window='Reset t0 to current decision; never info[drift].')],
        signs=[1.,1.,1.], std_floor=STD_FLOOR, standard_deviation='population, ddof=0',
        input_population='Valid pre-termination decisions only; no terminal padding.',
        privileged_inputs=[], future_inputs=[], own_orders_subtracted=False)


def validate_schema(value):
    if value != signal_schema():
        raise ValueError('Wrong R1-Total schema, feature ordering, units or observation contract.')


def extract_r1_total(observations):
    """Return [M,D,C] for one [67] observation or a batch [B,67].

    Copies outputs, never writes to input views, and returns float32 in the same
    NumPy/Torch family (and Torch device). No RNG or simulator calls.
    """
    if isinstance(observations, torch.Tensor):
        x=observations
        if x.ndim not in (1,2) or x.shape[-1]!=67 or not torch.is_floating_point(x) or not torch.isfinite(x).all():
            raise ValueError('R1-Total requires finite floating native observations [67] or [B,67].')
        if ((x[...,0]==0) & (x[...,3]!=0)).any():
            raise ValueError('Native raw cumulative change must be zero at reset.')
        return torch.stack((x[...,63],x[...,66]*10.,x[...,3]*10.),dim=-1).to(torch.float32).clone()
    x=np.asarray(observations)
    if x.ndim not in (1,2) or x.shape[-1]!=67 or not np.issubdtype(x.dtype,np.floating) or not np.isfinite(x).all():
        raise ValueError('R1-Total requires finite floating native observations [67] or [B,67].')
    if np.any((x[...,0]==0) & (x[...,3]!=0)):
        raise ValueError('Native raw cumulative change must be zero at reset.')
    return np.stack((x[...,63],x[...,66]*10.,x[...,3]*10.),axis=-1).astype(np.float32,copy=True)


class StreamingMoments:
    """Float64 parallel-Welford moments; freeze to native float32 buffers once."""
    def __init__(self):
        self.count=0
        self.mean=np.zeros(3,dtype=np.float64)
        self.m2=np.zeros(3,dtype=np.float64)

    def update(self, rows):
        x=np.asarray(rows,dtype=np.float64)
        if x.ndim!=2 or x.shape[1]!=3 or not np.isfinite(x).all():
            raise ValueError('Need finite signal rows [N,3].')
        if len(x)==0:return
        n=len(x);mean=x.mean(0);m2=((x-mean)**2).sum(0)
        delta=mean-self.mean;total=self.count+n
        self.m2+=m2+delta*delta*(self.count*n/total)
        self.mean+=delta*(n/total);self.count=total

    def statistics(self):
        if self.count<2:raise ValueError('At least two calibration decisions required.')
        raw=np.sqrt(np.maximum(self.m2/self.count,0.))
        return dict(count=self.count,mean=self.mean.tolist(),population_std=raw.tolist(),
            effective_std=np.maximum(raw,STD_FLOOR).tolist(),signs=[1.,1.,1.],std_floor=STD_FLOOR,ddof=0)
