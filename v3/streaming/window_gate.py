"""Compare the full training encoder and online API on identical weights."""
import importlib.util
from unittest.mock import patch

import torch
from plan_gate import check_plan
from polish_config import V3
from product import online_mode
from v3_model import LocalZero, Lookahead, TrainCTC, load_initial, write_json
from validate import double_norm


def legacy(sv):
    # Import the original LocalZero and original v2 backend by their own paths.
    spec = importlib.util.spec_from_file_location("historical_v3_model", V3 / "v3_model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    from streaming_sensevoice import SenseVoiceStream
    base = SenseVoiceStream(sv.model, 4, sv.info, "block_bidirectional", 3)
    return (module.LocalZero(base), module.Lookahead(base, 1), module.Lookahead(base, 2))


def stream(mode, x, c, r):
    # Larger capacity than the read window detects over-reading on short tiers.
    state = mode.init_state(1, c, max_tier_frames=16, device=x.device, dtype=x.dtype)
    assert state.max_hist_frames == 48
    outputs = []
    for start in range(0, x.size(1), c):
        final = start+c >= x.size(1)
        out = mode.forward_online(x[:, start:start+c], state, is_final=final)
        outputs.append(out.ctc_logits)
        if not final:
            for (k, v), conv in zip(state.attn, state.fsmn):
                assert k.shape == v.shape and k.size(2) == min(state.n_frames, 48)
                assert conv.size(1) == min(state.n_frames, 5)
            arrived = start+c
            expected = ((arrived-r)//c)*c if arrived >= r else 0
            assert state.n_frames == expected
    assert state.n_frames == x.size(1) and state.cache_frames == 0 and state.finished
    return torch.cat(outputs, dim=1)


@torch.no_grad()
def check():
    check_plan()
    sv = load_initial().to("cuda", dtype=torch.float64).eval()
    training = TrainCTC(sv).modes
    old = legacy(sv)
    x = torch.randn(1, 83, 560, dtype=torch.float64, device="cuda")
    result = {}
    norm = type(sv.layers[0].norm1)
    with patch.object(norm, "forward", double_norm):
        for c in (5, 9, 10, 16):
            lengths = [c] * (83//c) + [83%c]
            args = (x, torch.tensor([83], device="cuda"), torch.tensor([lengths], device="cuda"),
                    torch.tensor([c], device="cuda"))
            for r, mode in enumerate(training):
                online = online_mode(sv, r)
                assert online.init_state(1, c).max_hist_frames == max(3*c, 30)
                ref = mode.forward_reference(*args).ctc_logits
                emitted = stream(online, x, c, r)
                torch.testing.assert_close(ref, emitted, rtol=0, atol=1e-9)
                before = old[r].forward_reference(*args).ctc_logits
                if c >= 10:
                    assert torch.equal(ref, before)
                    assert torch.equal(emitted, stream(old[r], x, c, r))
                else:
                    assert (ref-before).abs().max().item() > 1e-8
                result[f"c{c}_r{r}"] = float((ref-emitted).abs().max())
    write_json("history_parity", dict(frames=83, dtype="fp64", max_abs=result))
