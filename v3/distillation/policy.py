"""Dev-only stopping and selection. Percentage points for WER, milliseconds for latency."""
from pathlib import Path
from statistics import mean
import json
import math

FIRST = 32
PLANNED = 4
LIMIT = 42
ALPHA = 0.1
INITIAL_BETA = 0.025
MIN_GAIN = 0.005
SUBS = ('dev-clean', 'dev-other')


def measures(record):
    cells = record['cells']
    if len(cells) != 36:
        raise ValueError('incomplete development grid')
    scores, short, word = [], [], []
    for sub, n, w in [('dev-clean', 2703, 54402), ('dev-other', 2864, 50948)]:
        for c in (5, 6, 7, 9, 11, 16):
            for r in range(3):
                row = cells[f'{sub}_c{c}_r{r}']
                wer = row['errors'] * 100 / w
                if ((row['utts'], row['words']) != (n, w) or not math.isfinite(wer)
                        or wer < 0 or not math.isclose(wer, row['wer'], abs_tol=1e-7)):
                    raise ValueError(f'invalid scores for {sub} c{c} r{r}')
                if c in (5, 11, 16):
                    scores.append(wer)
                if (c, r) == (5, 0):
                    short.append(wer)
        timing = record['audio_c5_r0'][sub]['word']
        if (not all(math.isfinite(timing[q]) for q in ('p50', 'p90'))
                or timing['p90'] < timing['p50'] or timing.get('n', 1) <= 0):
            raise ValueError(f'invalid latency for {sub}')
        word.extend([timing['p50'], timing['p90']])
    if not math.isclose(mean(scores), record['mean18'], abs_tol=1e-7):
        raise ValueError('mean18 does not match development grid')
    return dict(wer=mean(scores), short=mean(short), word=word)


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



def decide(folder, epoch):
    """Replay measured epochs only. Both stopping and ranking are dev-only."""
    if not FIRST < epoch <= LIMIT:
        raise ValueError('epoch outside the distillation budget')
    rows, gains, schedule = {}, {}, {}
    beta, stale, high = INITIAL_BETA, 0, None
    for e in range(FIRST, epoch + 1):
        record = json.loads((Path(folder) / f'dev_e{e}.json').read_text())
        if record.get('epoch', e) != e:
            raise ValueError('wrong development epoch')
        rows[e] = measures(record)
        g = gains[e] = delta(rows[e], rows[FIRST])
        if e == FIRST:
            continue
        schedule[e] = dict(alpha=ALPHA, beta=beta)
        # The first student establishes the reference for marginal gain.
        # Keep a high-water mark so a rebound from a bad epoch is not a win.
        if high is None or g['utility'] >= high + MIN_GAIN:
            high, stale = g['utility'], 0
        else:
            stale += 1
        loss = g['mean_gain_pp'] < 0 or g['short_gain_pp'] < 0
        if loss:
            beta *= 0.5
        stop = None
        if g['goal']:
            stop = 'dual_target'
        elif stale >= 2:
            stop = 'two_epoch_plateau'
        elif e == LIMIT:
            stop = 'budget_limit'
        if stop and e < epoch:
            raise ValueError(f'objective already stopped at e{e}: {stop}')

    def priority(e):
        gain = gains[e]
        return gain['goal'], gain['balanced'], gain['utility'], -e

    best = max(schedule, key=priority)
    chosen = best if gains[best]['balanced'] and gains[best]['utility'] > 0 else FIRST
    return dict(epoch=epoch, stop=stop, next_epoch=None if stop else epoch + 1,
                accuracy_loss=loss, beta_next=None if stop else beta,
                insufficient_epochs=stale, best_distilled=best, recommended=chosen,
                metrics=rows, gains=gains, schedule=schedule)
