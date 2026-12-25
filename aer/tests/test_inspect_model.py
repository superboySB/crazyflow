"""Model inventory must agree with the actual deployment and frozen text encoder."""

import pytest
import torch

from aer.inspect_model import policy_counts, text_counts


@pytest.mark.parametrize(
    ("variant", "online", "extra"),
    [
        ("micro", 303386, 31188),
        ("tiny", 1343866, 121748),
        ("small", 3378114, 481044),
        ("base", 16575466, 3030292),
    ],
)
def test_policy_inventory(variant: str, online: int, extra: int) -> None:
    """The fork training head vanishes, leaving exactly the matched BC modules."""
    with torch.random.fork_rng(devices=[]):
        jepa = policy_counts(variant, "fork", check=True)
        bc = policy_counts(variant, "fork_bc")
    assert jepa["trainable"] == online + extra
    assert jepa["deployed"] == bc["trainable"] == bc["deployed"] == online
    assert jepa["training_only"] == extra and bc["training_only"] == 0
    assert jepa["modules"].pop("dynamics") == {"trainable": extra, "deployed": 0}
    assert jepa["modules"] == bc["modules"]


def test_siglip_inventory() -> None:
    """The frozen encoder and runtime feature storage are accounted for separately."""
    counts = text_counts()
    assert sum(counts["modules"].values()) == counts["frozen"] == 110271744
    assert counts["trainable"] == 0
    assert counts["table_bytes"] == 16 * counts["selected_vector_bytes"] == 49152
