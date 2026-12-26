"""Qwen3.8-27B actor. Cache only the frozen lower stack, never a stale trainable layer."""

from __future__ import annotations

import base64
import io
import math
from dataclasses import dataclass

import torch
from pear.agent_loop.protocol import JsonBlockProtocol
from PIL import Image
from torch import nn
from torch.nn import functional as F

from aer_pear.learning import centered
from aer_pear.protocol import PREFIX, REMINDER, SUFFIX, parse, system
from aer_pear.weights import BASE


def kernels():
    """Use installed FLA rather than loading executable kernels from the Hub."""
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    from transformers.models.qwen3_5 import modeling_qwen3_5

    modeling_qwen3_5.torch_chunk_gated_delta_rule = chunk_gated_delta_rule


class Adapter(nn.Module):
    """Zero initial update; store optimizer moments and the two small matrices in FP32."""

    def __init__(self, layer, rank):
        super().__init__()
        self.layer = layer
        self.a = nn.Parameter(
            torch.empty(rank, layer.in_features, device=layer.weight.device, dtype=torch.float32)
        )
        self.b = nn.Parameter(
            torch.zeros(layer.out_features, rank, device=layer.weight.device, dtype=torch.float32)
        )
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))
        self.enabled = True
        self.scale = 2.0  # alpha = 2 * rank

    def forward(self, x):
        if not self.enabled:
            return self.layer(x)
        return (
            self.layer(x)
            + F.linear(F.linear(x, self.a.to(x.dtype)), self.b.to(x.dtype)) * self.scale
        )


@dataclass
class Tape:
    hidden: torch.Tensor
    arguments: list
    language: tuple | None = None
    # A tape contains one independent row per distinct prompt.
    actions: torch.Tensor | None = None
    sampler: torch.Tensor | None = None
    inverse: torch.Tensor | None = None

    def tokens(self):
        return self.actions.numel() + (0 if self.language is None else len(self.language[0]))


def camera(raw, width, blank=False):
    image = Image.open(io.BytesIO(base64.b64decode(raw))).convert("RGB")
    shape = (width, 32 * round(width * 9 / 16 / 32))
    if blank:
        return Image.new("RGB", shape, (127, 127, 127))
    return image.resize(shape, Image.Resampling.LANCZOS)


def conversation(history, window, width, ablation="none"):
    # Explicit input allow-list. Even an evaluation response with metrics cannot
    # feed a goal, global pose or map into the policy.
    instruction = history[-1]["instruction"]
    if ablation == "no_text":
        instruction = "Fly to the specified target and stop nearby."
    messages = [{"role": "system", "content": system(instruction)}]
    images = []
    begin = max(0, len(history) - 1 - window)
    for i in range(begin, len(history)):
        obs = history[i]
        raw = obs["state"]
        allowed = {
            "flight": ("move",),
            "clearance_cm": ("front", "right", "back", "left"),
            "odometry": ("forward_cm", "right_cm", "clockwise_deg"),
        }
        state = {
            group: {k: raw[group][k] for k in keys}
            for group, keys in allowed.items()
            if group != "clearance_cm" or ablation != "no_range"
        }
        if any(type(v) is not int for group in state.values() for v in group.values()):
            raise ValueError("Expected integer state values")
        if not 0 <= state["flight"]["move"] <= 9 or any(
            not 0 <= v <= 400 for v in state.get("clearance_cm", {}).values()
        ):
            raise ValueError("Invalid motion or clearance")
        text = JsonBlockProtocol.turn_text(state, REMINDER) + "\n[front]"
        images.append(camera(obs["image"], width, ablation == "no_rgb"))
        messages.append(
            {"role": "user", "content": [{"type": "text", "text": text}, {"type": "image"}]}
        )
        if i + 1 < len(history):
            code = history[i + 1]["state"]["flight"]["move"]
            messages.append({"role": "assistant", "content": PREFIX + str(code) + SUFFIX})
    return messages, images


class Actor:
    def __init__(self, base=BASE, rank=8, last=8, history=1, width=352, reason=0, model=None):
        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

        if reason < 0 or history < 0 or rank < 1 or width < 64 or width % 32:
            raise ValueError("Invalid actor settings")
        kernels()
        self.processor = AutoProcessor.from_pretrained(base, local_files_only=True)
        self.tok = self.processor.tokenizer
        self.tok.padding_side = "left"
        self.config = {
            "rank": rank,
            "last": last,
            "history": history,
            "width": width,
            "reason": reason,
        }
        self.width = width
        self.history = history
        self.reason = reason
        self.ablation = "none"
        self.stop_bias = 0.0
        if model is None:
            model, report = Qwen3_5ForConditionalGeneration.from_pretrained(
                base,
                local_files_only=True,
                dtype=torch.bfloat16,
                device_map={"": 0},
                attn_implementation="sdpa",
                output_loading_info=True,
            )
            if (
                report.get("missing_keys")
                or report.get("mismatched_keys")
                or report.get("error_msgs")
            ):
                raise RuntimeError(str(report)[:400])
            if any(not k.startswith("mtp.") for k in report.get("unexpected_keys", [])):
                raise RuntimeError("Unexpected keys outside the optional MTP head")
            if len(model.model.language_model.layers) != 64:
                raise ValueError("Expected the full 27B backbone")
        self.model = model.eval().requires_grad_(False)
        self.lm = model.model.language_model
        self.device = next(model.parameters()).device
        self.digits = torch.tensor(
            self.tok.encode("0123456789", add_special_tokens=False), device=self.device
        )
        if len(self.digits) != 10 or self.tok.convert_ids_to_tokens(self.digits.tolist()) != list(
            "0123456789"
        ):
            raise ValueError("Expected single-token motion codes")
        if not 0 < last <= len(self.lm.layers):
            raise ValueError(last)
        self.blocks = list(self.lm.layers)[-last:]
        for block in self.blocks:
            target = getattr(block, "self_attn", None)
            if target is None:
                target = block.linear_attn
                names = ["in_proj_qkv", "out_proj"]
            else:
                names = ["q_proj", "k_proj", "v_proj", "o_proj"]
            for name in names:
                setattr(target, name, Adapter(getattr(target, name), rank))
        self.adapters = [m for m in model.modules() if isinstance(m, Adapter)]
        self.trainable = {k: p for k, p in model.named_parameters() if p.requires_grad}
        self.counts = {
            "all_parameters": sum(p.numel() for p in model.parameters()),
            "trainable": sum(p.numel() for p in self.trainable.values()),
            "vision": sum(p.numel() for p in model.model.visual.parameters()),
        }
        if not self.counts["trainable"]:
            raise ValueError("No adapters")
        print("actor", self.counts, self.config, flush=True)

    def state(self):
        return {k: p.detach().cpu().clone() for k, p in self.trainable.items()}

    def load(self, weights):
        if weights.keys() != self.trainable.keys():
            raise ValueError("Incompatible adapter")
        with torch.no_grad():
            for name, p in self.trainable.items():
                v = weights[name]
                if v.shape != p.shape or not torch.isfinite(v).all():
                    raise ValueError(name)
                p.copy_(v)

    def inputs(self, histories, thinking=False):
        texts, images = [], []
        for h in histories:
            chat, imgs = conversation(h, self.history, self.width, self.ablation)
            prompt = self.processor.apply_chat_template(
                chat,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=thinking,
                reasoning_effort="low",
            )
            texts.append(prompt + ("" if thinking else PREFIX))
            images.extend(imgs)
        return self.processor(text=texts, images=images, padding=True, return_tensors="pt").to(
            self.device
        )

    @torch.no_grad()
    def _think(self, inputs, sample):
        """Bounded free-vocabulary tokens. Don't write generated reasoning into published logs."""
        n = self.reason
        stop = self.tok.convert_tokens_to_ids("</think>")
        generated = self.model.generate(
            **inputs,
            do_sample=sample,
            max_new_tokens=n,
            temperature=1.0,
            top_k=0,
            top_p=1.0,
            repetition_penalty=1.0,
            eos_token_id=stop,
            return_dict_in_generate=True,
            output_scores=True,
            use_cache=True,
        )
        prefix = inputs["input_ids"].size(1)
        new = generated.sequences[:, prefix:]
        pre = self.tok.encode("\n</think>\n\n" + PREFIX, add_special_tokens=False)
        post = self.tok.encode("\n\n" + PREFIX, add_special_tokens=False)
        pieces = []
        for item in new.tolist():
            k = item.index(stop) + 1 if stop in item else len(item)
            pieces.append((item[:k], post if stop in item else pre))
        rows = []
        indices = []
        targets = []
        batch = []
        topids = []
        topq = []
        size = max(len(s) + len(q) for s, q in pieces)
        for i, (s, q) in enumerate(pieces):
            pad = size - len(s) - len(q)
            rows.append((pad, s + q))
            for j, token in enumerate(s):
                indices.append(pad + prefix + j - 1)
                batch.append(i)
                targets.append(token)
                values, ids = generated.scores[j][i].float().softmax(-1).topk(32)
                topids.append(ids)
                topq.append(values)
        for field, v in [
            ("input_ids", self.tok.pad_token_id),
            ("attention_mask", 0),
            ("mm_token_type_ids", 0),
        ]:
            if field not in inputs:
                continue
            x = inputs[field]
            joined = []
            for i, (pad, s) in enumerate(rows):
                extra = s if field == "input_ids" else [int(field == "attention_mask")] * len(s)
                joined.append(torch.cat([x.new_full((pad,), v), x[i], x.new_tensor(extra)]))
            inputs[field] = torch.stack(joined)
        return (
            *[torch.tensor(x, device=self.device) for x in (batch, indices, targets)],
            torch.stack(topids),
            torch.stack(topq),
        )

    @torch.no_grad()
    def decide(self, histories, sample=False, record=False, temp=1.0):
        # Reuse one prefill for draws from an identical state only when no
        # independently generated language has preceded the motion token.
        keys = {}
        unique = []
        mapping = []
        for i, h in enumerate(histories):
            key = (
                i
                if self.reason
                else (
                    h[-1]["instruction"],
                    tuple((r["image"], str(r["state"])) for r in h[-self.history - 1 :]),
                )
            )
            if key not in keys:
                keys[key] = len(unique)
                unique.append(h)
            mapping.append(keys[key])
        x = self.inputs(unique, self.reason > 0)
        language = self._think(x, sample) if self.reason else None
        stored = []

        def capture(module, args, kwargs):
            stored.append((args[0] if not stored else None, kwargs))

        hooks = (
            [b.register_forward_pre_hook(capture, with_kwargs=True) for b in self.blocks]
            if record
            else []
        )
        try:
            output = self.model(**x, use_cache=False, logits_to_keep=1)
        finally:
            for hook in hooks:
                hook.remove()
        logits = output.logits[:, -1, self.digits].float()
        if self.stop_bias:
            if record or sample:
                raise ValueError("STOP calibration is evaluation only")
            logits[:, 0] += self.stop_bias
        inverse = torch.tensor(mapping, device=self.device)
        probs = (logits[inverse] / temp).softmax(-1)
        if not torch.isfinite(probs).all():
            raise FloatingPointError("Nonfinite rollout")
        codes = torch.multinomial(probs, 1).flatten() if sample else probs.argmax(-1)
        tape = None
        if record:
            if len(stored) != len(self.blocks) or stored[0][0].requires_grad:
                raise RuntimeError("Frozen prefix not isolated")
            tape = Tape(stored[0][0], [p[1] for p in stored], language, codes, probs, inverse)
        parsed = [parse(PREFIX + str(v) + SUFFIX) for v in codes.tolist()]
        return parsed, probs.tolist(), tape

    def _suffix(self, tape, temp):
        """Replay the trainable suffix with gradients and the exact multimodal positions."""
        x = tape.hidden
        for layer, kwargs in zip(self.blocks, tape.arguments, strict=True):
            x = layer(x, **kwargs)
        selected = self.model.lm_head(self.lm.norm(x[:, -1]))[:, self.digits].float()
        lp = (selected[tape.inverse] / temp).log_softmax(-1)
        return x, lp

    @torch.no_grad()
    def reference(self, tape, temp):
        """Run the unmodified pretrained policy on exactly the sampled contexts."""
        try:
            for layer in self.adapters:
                layer.enabled = False
            return self._suffix(tape, temp)[1]
        finally:
            for layer in self.adapters:
                layer.enabled = True

    def loss(self, tape, adv, temp=1.0, anchor=0.0):
        prior = self.reference(tape, temp) if anchor else None
        x, lp = self._suffix(tape, temp)
        motion = centered(lp, tape.actions, None, tape.sampler, full=True)
        delta = (lp.detach().exp() - tape.sampler).abs().amax()
        loss = -(motion * adv).sum()
        if tape.language is not None:
            seq, loc, tokens, ids, q = tape.language
            for i in range(0, len(seq), 64):
                part = slice(i, i + 64)
                hidden = x[seq[part], loc[part]]
                logp = self.model.lm_head(self.lm.norm(hidden)).float().log_softmax(-1)
                loss = (
                    loss - (centered(logp, tokens[part], ids[part], q[part]) * adv[seq[part]]).sum()
                )
        kl = lp.new_zeros(())
        if prior is not None:
            kl = F.kl_div(lp, prior, log_target=True, reduction="sum")
            loss = loss + anchor * kl
        return loss, delta, kl.detach()

    def imitate(self, histories, codes):
        x = self.inputs(histories)
        logits = (
            self.model(**x, use_cache=False, logits_to_keep=1).logits[:, -1, self.digits].float()
        )
        target = torch.tensor(codes, device=self.device)
        return F.cross_entropy(logits, target), (logits.argmax(-1) == target).float().mean()
