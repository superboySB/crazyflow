"""Load pinned INTACT-JEPA intent operators without importing its Lightning launcher."""

from __future__ import annotations

import ast
import hashlib
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import torch
from torch import nn

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import ModuleType

INTACT = Path("/intact")
HASHES = {
    "train.py": "9e551a1facba50e0e9ef5c0ee11d3afda68a0704071eaed790269d353803e512",
    "jepa.py": "8c2c04f5b388757fc8427c759acc4ae6ed42ec4e1403205d5199f9cc22b7268f",
    "module.py": "d9ffcb0d178ae3b375c9b0f33ac48a118ae606aec3a26d734f3e9881d6870f5f",
}


def module(name: str) -> ModuleType:
    """Use distinct module names so the SADL imports cannot be shadowed."""
    spec = importlib.util.spec_from_file_location("intact_" + name, INTACT / f"{name}.py")
    source = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(source)
    return source


def build_intent(aux: nn.ModuleDict) -> Callable:
    """Use upstream implementations of both intent families and their exact training loss."""
    for name, digest in HASHES.items():
        if hashlib.sha256((INTACT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected INTACT source: {name}")
    path = INTACT / "train.py"
    tree = ast.parse(path.read_text())
    functions = {"construct_intents", "paired_intent_action_loss"}
    selected = [f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name in functions]
    assert len(selected) == len(functions)
    definitions = {"torch": torch}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"), definitions)

    aux["intent"] = module("module").IntentActionActor(
        embed_dim=64, action_emb_dim=64, action_dim=20, hidden_dim=128, depth=3
    )
    model = module("jepa").JEPA(
        encoder=nn.Identity(),
        predictor=aux["predict"],
        action_encoder=aux["action"],
        projector=aux["project"],
        pred_proj=aux["decode"],
        intent_actor=aux["intent"],
        intent_mode="goal_displacement",
    )
    cfg = SimpleNamespace(
        loss=SimpleNamespace(intent=SimpleNamespace(local_weight=0.1, goal_weight=0.05))
    )

    def loss(z: torch.Tensor, x: torch.Tensor, u: torch.Tensor) -> dict:
        history = x[:, :, 37:57]
        if not torch.equal(history[:, 1:], u):
            raise ValueError("Issued control windows are misaligned")
        return definitions["paired_intent_action_loss"](model, z, history[:, :2], u, cfg)

    return loss
