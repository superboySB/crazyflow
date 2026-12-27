"""Keep just the skrl modules required to reproduce deterministic policy inference."""

import argparse
from pathlib import Path


def main():
    import torch

    p = argparse.ArgumentParser()
    p.add_argument("training_checkpoint", type=Path)
    p.add_argument("actor", type=Path)
    args = p.parse_args()
    data = torch.load(args.training_checkpoint, weights_only=True, map_location="cpu")
    assert set(data) == {"falcon1", "falcon2", "falcon3"}
    small = {
        uid: {name: state[name] for name in ("policy", "observation_preprocessor")}
        for uid, state in data.items()
    }
    for uid, state in small.items():
        assert all(t.isfinite().all() for layer in state.values() for t in layer.values())
        print(uid, list(state["policy"]))
    args.actor.parent.mkdir(parents=True, exist_ok=True)
    torch.save(small, args.actor)


if __name__ == "__main__":
    main()
