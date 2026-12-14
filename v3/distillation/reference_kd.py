"""Teacher targets matched to reference word and CTC subword occurrences."""
import json

import numpy as np
import torch
from torch.nn import functional as F

from test_eval import _word_spans, align
from v3_model import L, MODEL
from focus import confusion_loss

PIECES = tuple(json.loads((MODEL / "tokens.json").read_text()))
SPECIAL = (0, 1, 2)
FRAME_MS = 60
MAX_PEAK_DISTANCE_MS = 350


def word_pieces(ids, pieces):
    """Reuse the scorer's word boundaries and lexical normalization."""
    words, spans = [], []
    for word, indices in _word_spans([pieces[i] for i in ids]):
        for normalized in L.normalize_hyp(word):
            words.append(normalized)
            spans.append(indices)
    return words, spans


def teacher_anchors(reference_ids, frame_ids, frame_scores, pieces):
    """Return reference subword indices and the peaks of matching teacher tokens."""
    starts = np.r_[0, np.flatnonzero(frame_ids[1:] != frame_ids[:-1]) + 1]
    ends = np.r_[starts[1:], len(frame_ids)]
    runs = [(int(frame_ids[start]), start + int(frame_scores[start:end].argmax()))
            for start, end in zip(starts, ends) if frame_ids[start] not in SPECIAL]
    hyp_ids = [token for token, _ in runs]
    ref_words, ref_spans = word_pieces(reference_ids, pieces)
    hyp_words, hyp_spans = word_pieces(hyp_ids, pieces)
    anchors = {}
    correct_words = 0
    for ref, hyp, op in align(ref_words, hyp_words)["pairs"]:
        if op != "match":
            continue
        ref_indices, hyp_indices = ref_spans[ref], hyp_spans[hyp]
        if [reference_ids[i] for i in ref_indices] != [hyp_ids[i] for i in hyp_indices]:
            continue
        correct_words += 1
        for i,j in zip(ref_indices,hyp_indices):
            anchors[i] = runs[j][1]
    return sorted(anchors.items()), correct_words, len(ref_words)


def reference_peak_frames(emissions, ids):
    """CTC Viterbi alignment of the student's frame probabilities to the transcript.

    Columns in emissions are blank and each reference token occurrence in order.
    Repeated neighboring tokens require an intervening blank.
    """
    n_frames, width = emissions.shape
    assert len(ids) and width == len(ids) + 1
    columns = np.zeros(2 * len(ids) + 1, dtype=np.int64)
    columns[1::2] = np.arange(1, len(ids)+1)
    allowed_skip = np.zeros(len(columns), dtype=bool)
    allowed_skip[3::2] = np.asarray(ids[1:]) != np.asarray(ids[:-1])
    costs = emissions[:, columns]
    score = np.full(len(columns), -np.inf, dtype=np.float32)
    score[:2] = costs[0,:2]
    back = np.zeros(costs.shape, dtype=np.uint8)
    for t in range(1, n_frames):
        moves = np.stack((score, np.r_[-np.inf, score[:-1]],
                          np.r_[-np.inf, -np.inf, score[:-2]]))
        moves[2, ~allowed_skip] = -np.inf
        back[t] = moves.argmax(axis=0)
        score = moves.max(axis=0) + costs[t]
    state = len(columns)-1-int(score[-2] > score[-1])
    if not np.isfinite(score[state]):
        raise ValueError("Reference has no valid CTC path")
    best_frames = np.full(len(ids), -1, dtype=np.int64)
    best_scores = np.full(len(ids), -np.inf, dtype=np.float32)
    for t in range(n_frames-1, -1, -1):
        if state % 2:
            i = state // 2
            if costs[t,state] >= best_scores[i]:
                best_frames[i], best_scores[i] = t, costs[t,state]
        state -= int(back[t,state])
    assert (best_frames >= 0).all()
    return best_frames


def reference_kd(student_log_probs, teacher_logits, lengths, targets, target_lengths,
                 pieces=PIECES, diagnostics=False, timing=None):
    """Apply forward KL only to matching occurrences. The main CTC covers every word."""
    assert student_log_probs.shape == teacher_logits.shape
    with torch.no_grad():
        teacher_scores, teacher_ids = teacher_logits.float().log_softmax(dim=-1).max(dim=-1)
        teacher_scores, teacher_ids = teacher_scores.cpu().numpy(), teacher_ids.cpu().numpy()
        indices = F.pad(targets.clamp_min(0), (1,0))
        selected = student_log_probs.gather(-1, indices[:,None,:].expand(-1,student_log_probs.size(1),-1))
        if timing is not None:
            from delay import risk
            C,R = timing
            delay_sum = 0.
            delay_grad = np.zeros(tuple(selected.shape),dtype=np.float32)
        selected = selected.detach().float().cpu().numpy()
        lens, tlens, y = lengths.tolist(), target_lengths.tolist(), targets.tolist()
        batch_rows, teacher_frames, student_frames = [], [], []
        matching_words = total_words = excluded_by_window = 0
        for b,(length, target_length) in enumerate(zip(lens,tlens)):
            ids = y[b][:target_length]
            anchors, words, total = teacher_anchors(ids,teacher_ids[b,:length],teacher_scores[b,:length],pieces)
            matching_words += words
            total_words += total
            if not anchors:
                continue
            if timing is not None:
                value, grad = risk(selected[b,:length,:target_length+1],ids,anchors,C,R)
                delay_sum += value
                delay_grad[b,:length,:target_length+1] = grad
            peaks = reference_peak_frames(selected[b,:length,:target_length+1], ids)
            for i,t in anchors:
                # Indices refer to the same zero-based 60 ms encoder grid.
                if abs(int(peaks[i]) - t) * FRAME_MS > MAX_PEAK_DISTANCE_MS:
                    excluded_by_window += 1
                    continue
                batch_rows.append(b)
                teacher_frames.append(t)
                student_frames.append(int(peaks[i]))
    focused = 0
    if batch_rows:
        where = student_log_probs.device
        b = torch.tensor(batch_rows, device=where)
        t = torch.tensor(teacher_frames, device=where)
        s = torch.tensor(student_frames, device=where)
        teacher = teacher_logits[b,t].detach().float().log_softmax(dim=-1)
        student = student_log_probs[b,s].float()
        bonus, focused = confusion_loss(teacher, student)
        loss = ((teacher.exp() * (teacher-student)).sum() + 1.5 * bonus) / sum(lens)
    else:
        loss = student_log_probs[0,0,0] * 0.
    if timing is not None:
        # Exact first derivative wrt gathered log probabilities. Repeated occurrences
        # sharing a token are accumulated by gather's scatter-add backward.
        live = student_log_probs.gather(-1,indices.long()[:,None,:].expand(-1,student_log_probs.size(1),-1)).float()
        jac = torch.from_numpy(delay_grad).to(live.device)
        delay = (delay_sum + ((live-live.detach())*jac).sum()) / sum(lens)
        loss = (loss,delay)
    if diagnostics:
        return loss, {"matched_words": matching_words, "reference_words": total_words,
                      "matched_subwords": len(batch_rows), "focused_subwords": focused,
                      "candidate_subwords": len(batch_rows) + excluded_by_window,
                      "excluded_by_window": excluded_by_window}
    return loss


def smoke(device):
    pieces = ("<blank>", "<s>", "</s>", "▁a", "▁b", "▁c", "▁wrong")
    initial_logits = torch.full((1,8,7), -5., device=device)
    teacher = initial_logits.clone()
    for t,k in enumerate((3,0,6,0,5,0,0,0)):
        teacher[0,t,k] = 5.
    student = initial_logits.clone()
    for t,k in enumerate((0,3,0,4,0,5,0,0)):
        student[0,t,k] = 2.
    student.requires_grad_()
    ids = torch.tensor([[3,4,5]], device=device)
    lengths = torch.tensor([7], device=device)
    target_lengths = torch.tensor([3], device=device)
    wd = dict(pieces=pieces,diagnostics=True)
    loss, stats = reference_kd(student.log_softmax(-1),teacher,lengths,ids,target_lengths,**wd)
    assert stats == {"focused_subwords":0,"matched_words":2,"reference_words":3,"matched_subwords":2,
                     "candidate_subwords":2,"excluded_by_window":0}
    grad, = torch.autograd.grad(loss,student)
    expected = student.detach().double().requires_grad_()
    p = teacher[0,[0,4]].double().log_softmax(-1)
    q = expected[0,[1,5]].log_softmax(-1)
    wanted = (p.exp() * (p-q)).sum()/7
    gold, = torch.autograd.grad(wanted,expected)
    torch.testing.assert_close(loss.double(),wanted,atol=1e-7,rtol=1e-5)
    torch.testing.assert_close(grad.double(),gold,atol=1e-7,rtol=1e-5)
    assert torch.count_nonzero(grad[0,[0,2,3,4,6,7]]) == 0
    changed = teacher.clone()
    changed[0,2] = -3.
    changed[0,2,6] = 9.
    torch.testing.assert_close(reference_kd(student.log_softmax(-1),changed,lengths,ids,target_lengths,pieces=pieces),loss)
    repeated = np.array([[-5,0,0],[0,-5,-5],[-5,0,0]],dtype=np.float32)
    assert reference_peak_frames(repeated,[3,3]).tolist() == [0,2]
    all_wrong = teacher.clone()
    all_wrong[0,[0,4]] = -5.
    all_wrong[0,[0,4],6] = 5.
    assert reference_kd(student.log_softmax(-1),all_wrong,lengths,ids,target_lengths,pieces=pieces).item() == 0
    # Two occurrences of the same subword, separated by a blank. Exercise
    # both signs of the offset between teacher and student peaks.
    for teacher_pos, student_pos in [((1,12), (6,18)), ((6,18), (1,12))]:
        teacher_logits = torch.full((1,20,7), -5., device=device)
        student_logits = teacher_logits.clone()
        teacher_logits[...,0] = student_logits[...,0] = 1.
        teacher_logits[0,list(teacher_pos),3] = 6.
        student_logits[0,list(student_pos),3] = 4.
        student_logits.requires_grad_()
        target = torch.tensor([[3,3]], device=device)
        valid = torch.tensor([20], device=device)
        n_tokens = torch.tensor([2], device=device)
        actual, info = reference_kd(student_logits.log_softmax(-1), teacher_logits,
                                    valid, target, n_tokens, **wd)
        assert info == {"focused_subwords":0,"matched_words":2,"reference_words":2,"matched_subwords":1,
                        "candidate_subwords":2,"excluded_by_window":1}
        p = teacher_logits[0,teacher_pos[0]].double().log_softmax(-1)
        q = student_logits[0,student_pos[0]].double().log_softmax(-1)
        torch.testing.assert_close(actual.double(), (p.exp()*(p-q)).sum()/20,
                                   atol=1e-7, rtol=1e-5)
        window_grad, = torch.autograd.grad(actual, student_logits)
        changed_frames = window_grad[0].abs().sum(-1).nonzero().flatten().tolist()
        assert changed_frames == [student_pos[0]]
    # Only row zero confuses two lexical tokens. Row one is blank, row two
    # is correct and row three has an uncertain teacher.
    x = torch.tensor([[0.,-3.,-3.,1.,3.],[4.,-3.,-3.,1.,3.],
                      [0.,-3.,-3.,4.,1.],[0.,-3.,-3.,1.,3.]],device=device,requires_grad=True)
    y = torch.tensor([[0.,-3.,-3.,5.,0.]]*3 + [[0.,-3.,-3.,2.,1.9]],device=device)
    extra, used = confusion_loss(y.log_softmax(-1), x.log_softmax(-1))
    dx, = torch.autograd.grad(extra, x)
    assert used == 1 and dx[0,3] < 0 < dx[0,4]
    assert dx[0,:3].abs().max() < 1e-6 and dx[1:].abs().max() == 0
    return dict(**stats, lexical_gradient_verified=True, symmetric_350ms_window=True,
                wrong_word_teacher_gradient_zero=True, repeated_token_path=True,
                no_match_loss_zero=True, max_gradient_error=(grad.double()-gold).abs().max().item())
