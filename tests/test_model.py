import torch

from model import GPT1, count_parameters
from tests.helpers import overfit_single_batch, tiny_test_config


def make_model(**kw):
    torch.manual_seed(0)
    model = GPT1(tiny_test_config(**kw))
    model.eval()
    return model


def test_output_shapes():
    model = make_model()
    idx = torch.randint(0, 97, (3, 20))
    logits, loss = model(idx, targets=idx)
    assert logits.shape == (3, 20, 97)
    assert loss.dim() == 0


def test_causality_future_token_does_not_change_past_logits():
    model = make_model()
    idx = torch.randint(0, 97, (2, 16))
    changed = idx.clone()
    changed[:, 10] = (changed[:, 10] + 1) % 97        # change one token in the middle
    with torch.no_grad():
        a, _ = model(idx)
        b, _ = model(changed)
    # Positions before the change must be identical, the changed position onward may differ
    assert torch.allclose(a[:, :10], b[:, :10], atol=1e-6)
    assert not torch.allclose(a[:, 10:], b[:, 10:])


def test_left_padding_does_not_change_logits():
    model = make_model()
    seq = torch.randint(2, 97, (1, 12))
    pad = torch.zeros(1, 5, dtype=torch.long)           # 5 <pad> tokens on the left
    padded = torch.cat([pad, seq], dim=1)
    mask = torch.cat([torch.zeros(1, 5), torch.ones(1, 12)], dim=1)
    with torch.no_grad():
        plain, _ = model(seq)
        with_pad, _ = model(padded, attention_mask=mask)
    assert torch.allclose(plain, with_pad[:, 5:], atol=1e-5)


def test_right_padding_does_not_change_logits():
    model = make_model()
    seq = torch.randint(2, 97, (1, 12))
    padded = torch.cat([seq, torch.zeros(1, 4, dtype=torch.long)], dim=1)
    mask = torch.cat([torch.ones(1, 12), torch.zeros(1, 4)], dim=1)
    with torch.no_grad():
        plain, _ = model(seq)
        with_pad, _ = model(padded, attention_mask=mask)
    assert torch.allclose(plain, with_pad[:, :12], atol=1e-5)


def test_weight_tying():
    model = make_model()
    assert model.lm_head.weight is model.embeddings.token_emb.weight


def test_parameter_count_formula_matches_model():
    cfg = tiny_test_config()
    model = GPT1(cfg)
    assert count_parameters(cfg) == sum(p.numel() for p in model.parameters())


def test_paper_config_is_about_117M():
    from config import PAPER
    assert 110e6 < count_parameters(PAPER) < 125e6


def test_can_overfit_single_batch():
    torch.manual_seed(0)
    model = GPT1(tiny_test_config())
    final_loss = overfit_single_batch(model, vocab_size=97)
    assert final_loss < 0.05, final_loss
