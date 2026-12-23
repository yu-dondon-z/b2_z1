"""Separate simulation-only hypothesis. Do not use a simulator delay as an observation.

Test a short fixed joint-position prediction on the leg branch. Inputs, the
Z1 output, recurrent update and all gait/clearance guards remain unchanged.
No post-policy filter or attenuation of a protection signal is permitted.
"""
from contextlib import contextmanager
from unittest.mock import patch
import torch
import numpy as np

from study import digest, HERE
from feedback_trace import Dispatch
from policy import LEGS, ARM


def shifted(x, seconds):
    if not 0. <= seconds <= .012:
        raise ValueError("outside the fixed evaluation range")
    y=x.clone()
    rate=x[:,[34+k for k in LEGS]]/.05
    weight=(x[:,:1]/.15).clamp(0.,1.)
    y[:,[16+k for k in LEGS]]+=weight*(rate*seconds).clamp(-.04,.04)
    return y


def substitute(network,x,h,seconds):
    raw,hist,status=network(x,h)
    if seconds==0.0 or x[0,0]<=0.0:
        return raw,hist,status
    alt=shifted(x,seconds)
    predicted=network(alt,h)[0]
    result=raw.clone()
    result[:,:,LEGS]=predicted[:,:,LEGS]
    return result,hist,status


@contextmanager
def probe(tag):
    import advanced
    ms=int(tag[5:])
    if ms not in (0,4,6,8,10,12):
        raise ValueError(tag)

    class SplitTrial(Dispatch):
        def __init__(self,path):
            super().__init__(path)
            original=self.model
            self.model=lambda x,h: substitute(original,x,h,.001*ms)

    with patch.object(advanced,"Dispatch",SplitTrial):
        yield
