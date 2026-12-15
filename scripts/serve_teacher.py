"""Serve the released AWMAgent with simulation STOP and per-episode RNG seeds."""

import argparse
from http.server import HTTPServer

import numpy as np
import torch
from awm.cli import DEFAULT_CONFIG, check_base, checkpoint_contract
from awm.habitat_extensions.awm_agent import AWMAgent, AWMAgentConfig
from awm.scripts.awm_policy_server import PolicyState, make_handler

from scale_nav.teacher import EVAL_STOP


class EvaluationState(PolicyState):
    def reset(self, instruction, overrides=None):
        values = dict(overrides or {})
        seed = int(values.pop("eval_seed", 42))
        if not 0 <= seed < 2**32:
            raise ValueError("Expected an unsigned 32-bit seed")
        torch.manual_seed(seed)
        np.random.seed(seed)
        applied = super().reset(instruction, values)
        if overrides and "eval_seed" in overrides:
            applied["eval_seed"] = seed
        return applied


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--port", type=int, default=8620)
    parser.add_argument("--no-cuda-graph", action="store_true")
    parser.add_argument("--cpu-offload", action="store_true")
    args = parser.parse_args()

    contract = checkpoint_contract(args.checkpoint)
    if (contract["image_height"], contract["image_width"], contract["video_sample_stride"]) != (
        288,
        512,
        1,
    ):
        raise ValueError("Expected the published ScaleNav resolution and frame stride")
    cfg = AWMAgentConfig(
        model_path=args.checkpoint,
        pretrained_model_path=str(check_base(args.base_model)),
        config_path=str(DEFAULT_CONFIG),
        gpu_memory_mode="model_cpu_offload" if args.cpu_offload else "model_full_load",
        use_cuda_graph=not args.no_cuda_graph,
        use_gt_past=True,
        trim_chunk_overshoot=contract["chunk_overlap_frames"] > 0,
        traj_normalizer_override=contract["traj_normalizer"],
        symlog_c_override=contract["symlog_c"],
        **{
            key: contract[key]
            for key in (
                "num_video_frames",
                "chunk_overlap_frames",
                "ar_num_past_chunks",
                "max_attn_chunks",
                "use_special_memory",
                "use_continuous_history",
                "num_special_tokens",
                "special_memory_recent_chunks",
                "image_height",
                "image_width",
                "dtype",
            )
        },
        **EVAL_STOP,
    )
    agent = AWMAgent(cfg)
    state = EvaluationState(agent, dt=0.25, crop_square=False, deploy_contract=contract)
    # Keep reset, RNG state and all CUDA calls on the same thread.
    with HTTPServer(("127.0.0.1", args.port), make_handler(state)) as server:
        print(f"ScaleNav ready on http://127.0.0.1:{args.port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
