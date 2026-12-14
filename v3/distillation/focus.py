"""Extra exposure to evaluated tiers, without dropping the other streaming modes."""
import math
import random
from policy import TIERS


def batches(ds, rank, seed, updates):
    if ds.augment:
        raise ValueError('requires the unwarped student/teacher feature grid')
    rng = random.Random(f'{seed}:{ds.epoch}:{rank}:focus')
    order = list(range(len(ds.items)))
    rng.shuffle(order)
    # Each complete cycle has 3 batches per scored tier and 1 per other tier.
    cycle = [c for c in range(5, 17) for _ in range(3 if c in TIERS else 1)]
    rng.shuffle(cycle)
    total = 2 * updates
    sizes = {c: 0 for c in range(5, 17)}
    for i in range(total):
        sizes[cycle[i % len(cycle)]] += 1
    result = []
    for tier, count in sizes.items():
        members = order[-8*count:]
        del order[-8*count:]
        ds.assigned_tiers.update(dict.fromkeys(members, tier))
        members.sort(key=lambda i: ds.items[i]['t_est'] * (1+0.15*rng.random()))
        result.extend(members[j:j+8] for j in range(0, len(members), 8))
    rng.shuffle(result)
    assert len(order) < 8 and len(result) == total and all(len(x)==8 for x in result)
    return result


def confusion_loss(teacher, student):
    """Conditional lexical KL only where a confident correct teacher can disambiguate.

    Both inputs are log probabilities at already matched reference occurrences.
    Excluding blank and the two control IDs from the extra term gives its
    gradient zero sum over lexical logits and zero gradient on blank.
    """
    import torch
    with torch.no_grad():
        logp, token = teacher.max(-1)
        issued = student.argmax(-1) >= 3
        confidence = student.gather(1, token[:, None]).squeeze(1) - student[:, 3:].logsumexp(-1)
        use = (logp >= math.log(0.8)) & (token >= 3) & issued & (confidence < math.log(0.65))
    p = teacher[use, 3:].detach().log_softmax(-1)
    q = student[use, 3:].log_softmax(-1)
    return (p.exp() * (p - q)).sum(), p.size(0)
