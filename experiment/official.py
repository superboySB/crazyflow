"""Use the upstream CLI. Load all policy tensors from the verified checkpoint."""

import os
import runpy
import sys

import numpy as np
import timm


def main():
    mode = sys.argv.pop(1)
    make = timm.create_model

    def local(*args, **kw):
        # The complete observation encoder state is restored by workspace.load_payload.
        kw["pretrained"] = False
        return make(*args, **kw)

    timm.create_model = local
    if os.getenv("CF_SEED"):
        # The official workspace constructor overwrites the seed during checkpoint loading.
        import random

        import torch
        from diffusion_policy.workspace.base_workspace import BaseWorkspace

        restore = BaseWorkspace.load_payload

        def seeded(workspace, *args, **kw):
            result = restore(workspace, *args, **kw)
            seed = int(os.environ["CF_SEED"])
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            print("Rollout seed after restore", seed)
            return result

        BaseWorkspace.load_payload = seeded
    if mode == "evaluate":
        from experiment.observer import install

        install(os.environ["CF_OBSERVER"])
    from experiment.trace import attach

    folder = sys.argv[len(sys.argv) - 1 - sys.argv[::-1].index("--output_dir") + 1]
    save = attach(folder)
    try:
        runpy.run_path("imitate_episodes.py", run_name="__main__")
    finally:
        save()


if __name__ == "__main__":
    main()
