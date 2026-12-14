"""Match the same correctly recognized reference words across checkpoints."""
import numpy as np


def summarize(before, now):
    # Rows are (unique reference word ID, last-piece lag, whole-word lag).
    for rows in (before, now):
        if (rows.ndim != 2 or rows.shape[1] != 3 or not np.isfinite(rows).all()
                or len(np.unique(rows[:, 0])) != len(rows)):
            raise ValueError('invalid word IDs or non-finite timing')
    shared, i, j = np.intersect1d(before[:, 0], now[:, 0], assume_unique=True, return_indices=True)
    if not len(shared):
        raise ValueError('no correct words shared with baseline')

    def percent(values):
        med, tail = np.percentile(values, [50, 90])
        return dict(n=len(values), p50=float(med), p90=float(tail))

    def both(rows):
        return dict(last=percent(rows[:, 1]), word=percent(rows[:, 2]))

    return dict(n=len(shared), baseline=both(before[i]), student=both(now[j]),
                all_correct=both(now), baseline_correct=len(before))


def reduce_pairs(parts, subset, output, baseline):
    results = {}
    for c, r in parts[0]:
        key = f'{subset}_c{c}_r{r}'
        rows = np.concatenate([p[c, r] for p in parts])
        cache = output / f'baseline_{key}.npy'
        if baseline:
            np.save(cache, rows, allow_pickle=False)
        earlier = rows if baseline else np.load(cache, allow_pickle=False)
        results[key] = summarize(earlier, rows)
    return results
