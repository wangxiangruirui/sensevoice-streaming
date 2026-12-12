"""Exact expected first-emission tardiness over transcript-compatible CTC paths."""
import ctypes as ct
from pathlib import Path
import itertools
import numpy as np

_fn = ct.CDLL(str(Path(__file__).resolve().with_name('risk.so'))).ctc_risk
_fn.argtypes = [ct.c_int]*3 + [ct.c_void_p]*4
_fn.restype = ct.c_double


def costs(T, U, anchors, C, R):
    # All frames in a block commit together. Use the teacher peak's block
    # plus one encoder tick of slack, clipping the last block to the utterance.
    assert C > 0 and R >= 0
    commit = np.minimum(T, (np.arange(T)//C+1)*C+R)
    deadline = np.full(U, T+1)
    for i, frame in anchors:
        deadline[i] = commit[frame]+1
    return np.maximum(0, commit[:,None]-deadline[None,:]).astype(np.float64)/C


def risk(values, ids, anchors, C, R):
    T, W = values.shape
    U = len(ids)
    assert W == U+1 and U > 0 and T >= U and all(i > 0 for i in ids)
    x = np.ascontiguousarray(values, dtype=np.float64)
    y = np.ascontiguousarray(ids, dtype=np.int32)
    penalties = np.ascontiguousarray(costs(T, U, anchors, C, R))
    gradient = np.zeros_like(x)
    value = _fn(T, U, W, x.ctypes.data, y.ctypes.data, penalties.ctypes.data, gradient.ctypes.data)
    if not np.isfinite(value) or not np.isfinite(gradient).all():
        raise FloatingPointError("invalid CTC delay path")
    return value, gradient


def oracle():
    # Independent enumeration, including repeated symbols and ignored anchors.
    rng = np.random.default_rng(1212)
    worst = 0.
    for ids in ([1], [1,1], [1,2], [1,2,1]):
        T=7
        x=rng.normal(size=(T,len(ids)+1))
        for anchors in [[], [(0,0)], list(enumerate(range(len(ids))))]:
            val, grad = risk(x,ids,anchors,2,1)
            paths=[]
            for seq in itertools.product(range(3),repeat=T):
                occ=[]; route=[]; onset=[]
                for t,k in enumerate(seq):
                    if k and (not t or k!=seq[t-1]):
                        occ.append(k)
                        onset.append(t)
                    route.append(len(occ) if k else 0)
                if occ!=ids:
                    continue
                delay=sum(max(0,min(T,2*(onset[i]//2+1)+1)-min(T,2*(frame//2+1)+1)-1)/2
                          for i,frame in anchors)
                paths.append((route, np.exp(x[np.arange(T),route].sum()), delay))
            z=sum(w for _,w,_ in paths)
            target=sum(w*c for _,w,c in paths)/z
            gold=np.zeros_like(x)
            for route,w,c in paths:
                gold[np.arange(T),route] += w*(c-target)/z
            worst=max(worst, abs(val-target), np.abs(gold-grad).max())
    assert worst < 1e-9, worst
    assert costs(12,1,[(0,2)],5,0)[[0,4,5,11],0].tolist()==[0,0,.8,1.2]
    return float(worst)
