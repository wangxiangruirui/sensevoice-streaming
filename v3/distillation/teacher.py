"""Frozen official SenseVoice teacher on the original offline inference path."""
import torch
from v3_model import MODEL
from streaming_encoder import load_streaming_sensevoice


def teacher_model():
    wrapper = load_streaming_sensevoice(str(MODEL), keep_task_embedding=True, verbose=False)
    assert not wrapper.info['missing_keys'] and not wrapper.info['unexpected_keys']
    return wrapper.model.requires_grad_(False).eval().to('cuda',dtype=torch.bfloat16)


def teacher_logits(model, feats, lens):
    ids = [model.lid_dict['en'], 1, 2, model.textnorm_dict['woitn']]
    prefix = model.embed(torch.tensor(ids,device=feats.device)).expand(len(feats),-1,-1)
    # FunASR encoder applies sqrt(512) once and masks only padded frames.
    hidden, lengths = model.encoder(torch.cat([prefix, feats], 1), lens+4)
    logits = model.ctc.ctc_lo(hidden)[:,4:]
    assert logits.shape==(*feats.shape[:2],25055)
    return logits
