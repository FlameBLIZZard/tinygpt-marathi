import torch

from tinygpt.model import GPT, GPTConfig

SMALL = GPTConfig(vocab_size=100, block_size=16, n_layer=2, n_head=2, n_embd=32, dropout=0.0)


def test_shapes_and_loss_at_init_is_near_uniform():
    torch.manual_seed(0)
    m = GPT(SMALL)
    x = torch.randint(0, 100, (4, 16))
    logits, loss = m(x, x)
    assert logits.shape == (4, 16, 100)
    # an untrained model should be close to uniform: loss ~ ln(vocab)
    assert abs(loss.item() - torch.log(torch.tensor(100.0)).item()) < 0.5


def test_weights_are_tied():
    m = GPT(SMALL)
    assert m.head.weight.data_ptr() == m.tok_emb.weight.data_ptr()


def test_causality_future_tokens_do_not_change_past_logits():
    torch.manual_seed(0)
    m = GPT(SMALL).eval()
    x = torch.randint(0, 100, (1, 10))
    y = x.clone()
    y[0, 7:] = (y[0, 7:] + 1) % 100
    lx, _ = m(x)
    ly, _ = m(y)
    assert torch.allclose(lx[0, :7], ly[0, :7], atol=1e-5)
    assert not torch.allclose(lx[0, 7:], ly[0, 7:])


def test_can_overfit_one_batch():
    torch.manual_seed(0)
    m = GPT(SMALL)
    opt = m.configure_optimizer(lr=3e-3, weight_decay=0.0)
    x = torch.randint(0, 100, (2, 17))
    for _ in range(150):
        _, loss = m(x[:, :-1], x[:, 1:])
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.1


def test_default_config_is_about_10m_params():
    n = GPT(GPTConfig()).num_params()
    assert 9e6 < n < 12e6


def test_generate_extends_sequence():
    m = GPT(SMALL).eval()
    out = m.generate(torch.zeros((1, 1), dtype=torch.long), max_new_tokens=20, top_k=5)
    assert out.shape == (1, 21)
