"""Check masked pooling and raw cache keys without downloading model weights."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("sentencepiece")

from scripts.cache_full_text import encode_umt5


class Tokens(dict):
    def to(self, device):
        return SimpleNamespace(**{k: v.to(device) for k, v in self.items()})


class Tokenizer:
    eos_token_id = 1

    def __call__(self, texts, **kwargs):
        assert kwargs["add_special_tokens"]
        ids = torch.tensor([[8, 1, 0] if s == "Go." else [9, 8, 1] for s in texts])
        return Tokens(input_ids=ids, attention_mask=(ids != 0).long())


class Encoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1), requires_grad=False)

    def forward(self, ids, attention_mask):
        assert not torch.is_grad_enabled()
        # A large value on a padded token makes an unmasked average easy to detect.
        values = ids.masked_fill(~attention_mask.bool(), 900).bfloat16()
        return (values[..., None].expand(-1, -1, 4096),)


def test_masked_pooling_preserves_eos_and_exact_keys():
    texts = ["Go.", "go. ", "See?"]
    pooled, seq = encode_umt5(texts, Tokenizer(), Encoder(), batch_size=2, keep_tokens=True)
    assert list(pooled) == list(seq) == texts
    for key, n, value in zip(texts, [2, 3, 3], [4.5, 6.0, 6.0], strict=True):
        assert seq[key].shape == (n, 4096) and seq[key].dtype == torch.bfloat16
        torch.testing.assert_close(pooled[key], torch.full((4096,), value))
    _, empty = encode_umt5(texts, Tokenizer(), Encoder(), batch_size=2, keep_tokens=False)
    assert empty == {}


def test_missing_eos_rejected():
    tokenizer = Tokenizer()
    tokenizer.eos_token_id = 42
    with pytest.raises(ValueError, match="EOS"):
        encode_umt5(["Go."], tokenizer, Encoder(), batch_size=2, keep_tokens=True)
