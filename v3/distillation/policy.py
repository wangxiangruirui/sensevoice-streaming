"""Development-only selection. WER is in percentage points, delay is in ms."""
import json
import math
from pathlib import Path
from statistics import mean

FIRST, PLANNED, LIMIT = 40, 4, 46
ALPHA, INITIAL_BETA = 0.1, 0.025
MIN_GAIN, TARGET = 0.005, 0.03
TIERS = (5, 6, 7, 9, 11, 16)
SUBSETS = {'dev-clean': (2703, 54402), 'dev-other': (2864, 50948)}


def measures(record):
    cells, pairs = record['cells'], record['paired_dev']
    expected = {f'{s}_c{c}_r{r}' for s in SUBSETS for c in TIERS for r in range(3)}
    if set(cells) != expected or set(pairs) != expected:
        raise ValueError('incomplete development grid')
    scores, short, shifts = [], [], {'p50': [], 'p90': []}
    for key in sorted(expected):
        row, pair = cells[key], pairs[key]
        n, w = SUBSETS[key.split('_')[0]]
        wer = row['errors'] * 100 / w
        if ((row['utts'], row['words']) != (n, w) or not math.isfinite(wer)
                or wer < 0 or not math.isclose(wer, row['wer'], abs_tol=1e-7)):
            raise ValueError(f'invalid scores for {key}')
        scores.append(wer)
        if key.endswith('_c5_r0'):
            short.append(wer)
        if not 0 < pair['n'] <= w:
            raise ValueError('missing paired words')
        for model in ('baseline', 'student'):
            t = pair[model]['word']
            if t['n'] != pair['n'] or not math.isfinite(t['p50']+t['p90']) or t['p50'] > t['p90']:
                raise ValueError(f'invalid paired delays for {key}')
        for q in shifts:
            shifts[q].append(pair['student']['word'][q] - pair['baseline']['word'][q])
    med, tail = mean(shifts['p50']), mean(shifts['p90'])
    worst = max(max(x) for x in shifts.values())
    # Prevent an aggregate win from hiding a large local regression.
    eligible = med <= 0 and tail <= 0 and worst <= 10
    return dict(wer=mean(scores), short=mean(short), word_p50_delta=med,
                word_p90_delta=tail, worst_ms=worst, eligible=eligible)


def read_dev(folder, label):
    return measures(json.loads((Path(folder)/f'dev_{label}.json').read_text()))


def priority(row):
    return (not row['eligible'], row['wer'], row['word_p90_delta'], row['word_p50_delta'])


def decide(folder, epoch):
    if not FIRST < epoch <= LIMIT:
        raise ValueError('epoch outside the distillation budget')
    rows = {FIRST: read_dev(folder, f'e{FIRST}')}
    if not rows[FIRST]['eligible']:
        raise ValueError('baseline must match itself')
    ref = rows[FIRST]['wer']
    beta, stale, best_progress = INITIAL_BETA, 0, None
    schedule = {}
    for e in range(FIRST+1, epoch+1):
        rec = json.loads((Path(folder)/f'dev_e{e}.json').read_text())
        if rec['epoch'] != e:
            raise ValueError('wrong development epoch')
        row = rows[e] = measures(rec)
        schedule[e] = dict(alpha=ALPHA, beta=beta)
        # Progress is measured against earlier candidates, always prioritizing
        # a feasible model over a lower WER that violates the delay guard.
        if (best_progress is None or (row['eligible'] and not best_progress['eligible'])
                or (row['eligible'] == best_progress['eligible']
                    and row['wer'] <= best_progress['wer'] - MIN_GAIN)):
            best_progress, stale = row, 0
        else:
            stale += 1
        if row['wer'] > ref:
            beta = max(0.00625, beta / 2)
        elif not row['eligible']:
            beta = min(0.05, beta * 1.5)
        stop = None
        if row['eligible'] and ref-row['wer'] >= TARGET:
            stop = 'dual_target'
        elif stale >= 2:
            stop = 'two_epoch_plateau'
        elif e == LIMIT:
            stop = 'budget_limit'
        if stop and e < epoch:
            raise ValueError('unexpected steps after stop')
    best = min(schedule, key=lambda e: priority(rows[e]))
    keep = rows[best]['eligible'] and rows[best]['wer'] < ref
    return dict(epoch=epoch, stop=stop, next_epoch=None if stop else epoch+1,
                beta_next=None if stop else beta, insufficient_epochs=stale,
                best_distilled=best, recommended=best if keep else FIRST,
                metrics=rows, schedule=schedule)


def select(folder, plan):
    """Evaluate one predeclared averaged checkpoint alongside individual epochs."""
    best = plan['best_distilled']
    label = f'e{best}'
    stats = plan['metrics'][best]
    avg = read_dev(folder, 'avg')
    if priority(avg) < priority(stats):
        label, stats = 'avg', avg
    recommend = label if stats['eligible'] and stats['wer'] < plan['metrics'][FIRST]['wer'] else f'e{FIRST}'
    return label, recommend, avg
