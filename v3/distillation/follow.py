"""Epoch boundary checks. The training ranks stay alive across all decisions."""
import hashlib
import json
import math

from policy import ALPHA, FIRST, decide, select


def load(path):
    return json.loads(path.read_text())


def after_dev(folder, epoch, weights):
    """Check that the student actually trained with the policy being evaluated."""
    decision = decide(folder, epoch)
    used = decision['schedule'][epoch]
    if tuple(weights) != (used['alpha'], used['beta']):
        raise ValueError(f'wrong loss coefficients in e{epoch}: {weights}')
    return decision


def record_decision(folder, epoch, weights, save):
    """Persist and log the same decision that is broadcast to all ranks."""
    plan = after_dev(folder, epoch, weights)
    save(f'decision_e{epoch}.json', plan)
    save('schedule.json', plan['schedule'])
    if plan['stop']:
        save('training_done.json', plan)
    print('Dev decision', json.dumps(plan, allow_nan=False), flush=True)
    return plan


def resume_weights(folder, epoch, weights):
    replay = after_dev(folder, epoch, weights)
    saved = load(folder / f'decision_e{epoch}.json')
    if json.loads(json.dumps(replay)) != saved or saved['schedule'] != load(folder / 'schedule.json'):
        raise ValueError('saved decision or schedule disagrees with development metrics')
    return next_weights(replay)


def next_weights(plan):
    if plan['stop'] or plan['next_epoch'] != plan['epoch'] + 1:
        raise ValueError('no next epoch')
    return ALPHA, plan['beta_next']


def final_plan(folder):
    marker = load(folder / 'training_done.json')
    replay = decide(folder, marker['epoch'])
    # JSON turns integer epoch keys into strings.
    if not replay['stop'] or json.loads(json.dumps(replay)) != marker:
        raise ValueError('terminal decision disagrees with development metrics')
    return replay


def fingerprint(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def verify():
    from arm import BASELINE_SHA, OUT, UPDATES, save_json
    plan = final_plan(OUT)
    e = plan['epoch']
    chosen, recommended, _ = select(OUT, plan)
    selected = load(OUT / 'selection.json')
    paired = load(OUT / 'paired_latency.json')
    sha = fingerprint(OUT / 'best_streaming_ctc.pt')
    assert load(OUT / 'smoke.json')['passed']
    assert selected['label'] == chosen == paired['label']
    assert selected['recommended'] == recommended
    assert selected['sha256'] == sha == paired['sha256']
    assert sha == load(OUT / f'dev_{chosen}.json')['sha256'] == load(OUT / 'recipe.json')['sha256']
    assert paired['baseline_sha256'] == BASELINE_SHA == load(OUT / 'dev_e40.json')['sha256']
    assert len(paired['cells']) == 9 and len(load(OUT / 'test_wer.json')['cells']) == 36
    assert (OUT / 'REPORT.md').stat().st_size
    steps = (e - FIRST) * UPDATES
    for rank in range(8):
        count = 0
        with (OUT / f'rank{rank}.jsonl').open() as stream:
            for count, line in enumerate(stream, 1):
                row = json.loads(line)
                epoch = FIRST + 1 + (count - 1) // UPDATES
                used = plan['schedule'][epoch]
                assert row['step'] == count and row['epoch'] == epoch and math.isfinite(row['loss'])
                assert (row['alpha'], row['beta']) == (used['alpha'], used['beta'])
        assert count == steps
    archive = OUT / 'baseline_archive'
    assert fingerprint(archive / 'best_streaming_ctc.pt') == load(archive / 'recipe.json')['sha256']
    directory = 'baseline_archive/' if recommended == f'e{FIRST}' else ''
    results = load(OUT / 'comparison.json')
    save_json('final.json', dict(comparison=results, epoch=e, steps=steps, stop=plan['stop'], best_distilled=chosen,
              sha256=sha, recommended=recommended, verified=True,
              recommended_checkpoint=directory + 'best_streaming_ctc.pt'))
    save_json('progress.json', dict(phase='verified', epoch=e, step=steps, recommended=recommended, stop=plan['stop']))


if __name__ == '__main__':
    verify()
