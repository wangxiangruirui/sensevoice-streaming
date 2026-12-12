"""Dev-only stopping and selection. Percentage points for WER, milliseconds for latency."""
from pathlib import Path
from statistics import mean
import json
import math

LIMIT=42
SUBS=('dev-clean','dev-other')

def measures(record):
    cells=record['cells']
    assert len(cells)==36
    scores=[]
    for sub,n,w in [('dev-clean',2703,54402),('dev-other',2864,50948)]:
        for c in (5,11,16):
            for r in range(3):
                v=cells[f'{sub}_c{c}_r{r}']
                assert (v['utts'],v['words'])==(n,w)
                scores.append(v['errors']*100/w)
    assert math.isclose(mean(scores),record['mean18'],abs_tol=1e-7)
    t=record['audio_c5_r0']
    return dict(wer=mean(scores),short=mean(cells[f'{s}_c5_r0']['wer'] for s in SUBS),
                word=[t[s]['word'][q] for s in SUBS for q in ('p50','p90')])

def delta(x,base):
    # Positive gains are good. Avoid rewarding a large latency win for every
    # extra millisecond at the expense of recognition.
    a=base['wer']-x['wer']
    b=base['short']-x['short']
    ms=[p-q for p,q in zip(base['word'],x['word'])]
    typical=mean(ms[::2])
    tail=mean(ms[1::2])
    balanced=a>=0 and b>=0 and min(ms)>=0
    goal=balanced and a>=.02 and typical>=10 and tail>=5
    utility=.75*a+.25*b+.001*min(20,typical)+.0005*min(20,tail)-.002*max(0,-min(ms))
    return dict(mean_gain_pp=a,short_gain_pp=b,p50_gain_ms=typical,p90_gain_ms=tail,
                worst_gain_ms=min(ms),balanced=balanced,goal=goal,utility=utility)

def decide(folder,epoch):
    rows={e:measures(json.loads((Path(folder)/f'dev_e{e}.json').read_text())) for e in range(32,epoch+1)}
    gains={e:delta(x,rows[32]) for e,x in rows.items()}
    def key(e):
        g=gains[e]
        return (g['goal'],g['balanced'],g['utility'],-e)
    best=max(range(33,epoch+1),key=key)
    chosen=best if gains[best]['balanced'] and gains[best]['utility']>0 else 32
    cur=gains[epoch]
    stop=None
    if gains[best]['goal']:
        stop='dual_target'
    elif epoch>=LIMIT:
        stop='budget_limit'
    elif epoch>=38:
        prev=max(gains[e]['utility'] for e in range(33,epoch-1))
        recent=max(gains[e]['utility'] for e in [epoch-1,epoch])
        if recent-prev<.005:
            stop='two_epoch_plateau'
        elif gains[best]['balanced'] and cur['utility']-gains[epoch-1]['utility']<.005:
            stop='balanced_and_flat'
        elif epoch>=40 and cur['utility']-gains[epoch-2]['utility']<.01:
            stop='weak_late_progress'
    if cur['mean_gain_pp']<-.02 or cur['short_gain_pp']<-.05:
        beta=.06 if epoch==36 else .025
    elif cur['p50_gain_ms']<10 and cur['mean_gain_pp']>=0:
        beta=.12
    else:
        beta=.06
    # Keep optimizer state. Use a short, small LR increase for recovery.
    high,low={37:(3e-6,3e-6),38:(3e-6,2e-6),39:(2e-6,1.5e-6),
              40:(1.5e-6,1e-6)}.get(epoch+1,(1e-6,1e-6))
    return dict(epoch=epoch,stop=stop,next_epoch=None if stop else epoch+1,
                beta_next=beta,lr_high=high,lr_low=low,best_distilled=best,
                recommended=chosen,metrics=rows,gains=gains)
