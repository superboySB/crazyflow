"""CPU contracts for the PEAR learner. Requires the pinned protocol, no checkpoint or simulator."""

import base64
import io
import json
import random
from copy import deepcopy
from types import SimpleNamespace

import pytest
from PIL import Image

torch = pytest.importorskip("torch")

from aer_pear import train
from aer_pear.learning import advantages, centered, outcome
from aer_pear.loops import rows_for, validation
from aer_pear.policy import conversation
from aer_pear.protocol import PREFIX, SUFFIX, action, parse


def test_group_normalization_and_filter():
    scores = torch.tensor([[0.0, 1.0, 2.0], [3.0, 3.0, 3.0], [6.0, 10.0, 14.0]])
    adv, keep = advantages(scores)
    unit = torch.tensor([-1.0, 0.0, 1.0])
    assert keep.tolist() == [True, False, True]
    torch.testing.assert_close(adv, torch.stack([unit / 1.000001, unit * 0, 4 * unit / 4.000001]))
    for bad in (scores[0], scores[:, :1], torch.tensor([[float("nan"), 1.0]])):
        with pytest.raises(ValueError):
            advantages(bad)


def test_grpo_replaces_flat_groups_and_checks_resets(monkeypatch):
    # Two independent draws. First try has no variance, then only draw 1 succeeds.
    param = torch.tensor(1.0, requires_grad=True)
    outcomes = iter(([0, 0], [0, 1], [0, 1]))
    resets = iter((["a", "a"], ["b", "b"], ["c", "d"]))
    task = {"id": "train-0"}
    args = SimpleNamespace(
        groups=1,
        draws=2,
        port=0,
        limit=10,
        batch=2,
        temp=1.0,
        easy_steps=0,
        resample_limit=2,
        anchor=0.0,
        reward="binary",
    )

    def rollout(policy, rows, *args, **kw):
        assert rows == [task, task] and kw["record"]
        obs = [
            {"reward": s, "reason": "model_stop", "metrics": {"success": bool(s), "spl": s}}
            for s in next(outcomes)
        ]
        return obs, [[], []], next(resets), [([1, 0], SimpleNamespace(tokens=lambda: 2))]

    def loss(tape, adv, temp, anchor):
        assert adv[0] > 0 and adv[1] < 0
        return param * adv[0], torch.tensor(0.0), torch.tensor(0.0)

    monkeypatch.setattr(train, "rollout", rollout)
    policy = SimpleNamespace(device="cpu", loss=loss)
    stats, trials = train.update_grpo(policy, [task], random.Random(0), args, 1)
    assert [x["accepted"] for x in trials] == [False, True]
    assert stats["episodes"] == 4 and stats["filtered"] == 1 and stats["tokens"] == 2
    assert param.grad.item() == pytest.approx(0.25 / (0.5**0.5 + 1e-6))
    with pytest.raises(ValueError, match="reset"):
        train.update_grpo(policy, [task], random.Random(0), args, 2)


@pytest.mark.parametrize("full", [True, False], ids=["motion_10", "language_top32"])
def test_centered_score_gradient(full):
    # In the retained support, the centered logit gradient is one_hot(token)-q.
    # The remaining sampler mass is spread over the tail in trainer proportions.
    vocab = 10 if full else 43
    line = torch.linspace(-1.0, 1.0, vocab)
    x = torch.stack((line, -line)).requires_grad_()
    logp = x.log_softmax(-1)
    sampler = (-0.7 * x.detach()).softmax(-1)
    tokens = torch.tensor([0, 1])  # top entry in row 0, outside the top 32 in row 1
    ids = None
    q = expected = sampler
    if not full:
        q, ids = sampler.topk(32)
        mask = torch.zeros_like(sampler, dtype=torch.bool).scatter_(1, ids, True)
        tail = x.detach().masked_fill(mask, -torch.inf).softmax(-1)
        expected = torch.where(mask, sampler, tail * (sampler * ~mask).sum(-1, keepdim=True))
    q = q.detach().requires_grad_()
    scores = centered(logp, tokens, ids, q, full=full)
    assert scores.shape == (2,)
    scores.sum().backward()
    torch.testing.assert_close(x.grad, torch.nn.functional.one_hot(tokens, vocab) - expected)
    assert q.grad is None
    matched = logp.detach().exp()
    head = matched if full else matched.gather(1, ids)
    torch.testing.assert_close(centered(logp, tokens, ids, head, full=full), logp[[0, 1], tokens])


@pytest.mark.parametrize(
    ("reason", "final", "steps", "success", "expected"),
    [
        ("model_stop", 1.0, 40, True, 1.4425),
        ("collision", 10.0, 60, False, -0.58),
        ("max_steps", 0.0, 100, False, 0.30),
        ("model_stop", 4.0, 0, False, 0.0),
    ],
)
def test_reward_contract(reason, final, steps, success, expected):
    info = {
        "success": success,
        "spl": 0.8 if success else 0.0,
        "reference_distance_m": 4.0,
        "final_distance_m": final,
    }
    result = {"reward": int(success), "reason": reason, "step": steps, "metrics": info}
    assert outcome({}, result, "progress") == pytest.approx(expected)
    assert outcome({}, result, "binary") == float(success)
    with pytest.raises(ValueError):
        outcome({}, result, "unknown")


def test_protocol():
    for code in range(10):
        assert action(code) == {"flight": {"move": code}}
        assert parse(PREFIX + str(code) + SUFFIX) == code
    hidden = PREFIX + "2" + SUFFIX + "</think>"
    assert parse(hidden + PREFIX + "9" + SUFFIX) == 9
    for text in [
        hidden,
        '{"flight":{"move":0}}',
        '```json\n{"flight":{"move":1,"target":2}}\n```',
        *(PREFIX + v + SUFFIX for v in ("true", "-1", "10", "2.0", "NaN", '"1"', "x")),
    ]:
        with pytest.raises(ValueError):
            parse(text)


def _obs(move):
    data = io.BytesIO()
    Image.new("RGB", (64, 36), (10 + move, 20, 30)).save(data, format="JPEG")
    return {
        "image": base64.b64encode(data.getvalue()).decode(),
        "instruction": "Approach the red cabinet.",
        "state": {
            "flight": {"move": move},
            "clearance_cm": {"front": 100, "right": 0, "back": 400, "left": 265},
            "odometry": {"forward_cm": 3, "right_cm": -2, "clockwise_deg": 18},
        },
    }


def test_conversation_filters_each_frame_and_limits_history():
    clean = [_obs(4), _obs(7)]
    dirty = deepcopy(clean)
    for obs in dirty:
        obs.update(target="secret", metrics={"spl": 123})
        obs["state"].update(target="secret", metrics="hidden", position=[1, 2, 3])
        for field in ("flight", "odometry", "clearance_cm"):
            obs["state"][field].update(target="secret", metrics="hidden")
    expected, pixels = conversation(clean, 1, 64)
    chat, images = conversation([{"image": "expired"}, *dirty], 1, 64)
    assert chat == expected and [i.tobytes() for i in images] == [i.tobytes() for i in pixels]
    assert [m["role"] for m in chat] == ["system", "user", "assistant", "user"]
    assert parse(chat[2]["content"]) == 7
    for message, obs in zip(chat[1::2], clean, strict=True):
        assert json.loads(message["content"][0]["text"].splitlines()[0]) == obs["state"]
    single, _ = conversation(dirty, 0, 64)
    assert single == [chat[0], chat[-1]]
    assert "red cabinet" not in str(conversation(dirty, 1, 64, "no_text")[0])
    assert "clearance_cm" not in str(conversation(dirty, 1, 64, "no_range")[0])
    assert all(
        im.getextrema() == ((127, 127),) * 3 for im in conversation(dirty, 1, 64, "no_rgb")[1]
    )


@pytest.mark.parametrize(
    ("index", "group", "field", "value"),
    [
        (0, "odometry", "forward_cm", {"target": "secret"}),
        (0, "clearance_cm", "front", 401),
        (1, "clearance_cm", "left", -1),
        (1, "flight", "move", "secret"),
        (1, "flight", "move", True),
        (0, "flight", "move", 10),
    ],
)
def test_observation_leaves_must_be_valid_integers(index, group, field, value):
    history = [_obs(0), _obs(4)]
    history[index]["state"][group][field] = value
    with pytest.raises(ValueError):
        conversation(history, 1, 64)


@pytest.fixture
def expert(tmp_path):
    folder = tmp_path / "expert"
    folder.mkdir()
    rows = [
        {"id": split + "-0", "split": split, "instruction": _obs(0)["instruction"]}
        for split in ("train", "val", "novel", "test")
    ]
    digest = "a" * 64
    (tmp_path / "expert-summary.json").write_text(
        json.dumps({"tasks_sha256": digest, "success": 1})
    )
    record = {"id": "train-0", "observations": [_obs(0), _obs(4)], "actions": [4, 0]}

    def load():
        (folder / (record["id"] + ".json")).write_text(json.dumps(record))
        return train.bc_data(folder, digest, rows)

    return record, load


def test_bc_observes_only_prefix(expert):
    row, load = expert
    examples = load()
    assert examples == [(row["observations"][:1], 4), (row["observations"], 0)]


@pytest.mark.parametrize("split", ["val", "novel", "test"])
def test_bc_rejects_held_out_even_with_identical_instruction(expert, split):
    row, load = expert
    row["id"] = split + "-0"
    with pytest.raises(ValueError):
        load()


@pytest.mark.parametrize(
    "bad", ["instruction", "previous", "future", "early_stop", "unfinished", "bool", "range"]
)
def test_bc_rejects_corrupt_trajectory(expert, bad):
    row, load = expert
    first, second = row["observations"]
    if bad == "instruction":
        first["instruction"] = "Secret goal"
    elif bad == "previous":
        second["state"]["flight"]["move"] = 3
    elif bad == "future":
        first["state"]["flight"]["move"] = 4
    else:
        row["actions"] = {
            "early_stop": [0, 0],
            "unfinished": [4, 3],
            "bool": [4, False],
            "range": [10, 0],
        }[bad]
        second["state"]["flight"]["move"] = row["actions"][0]
    with pytest.raises(ValueError):
        load()


def test_validation_reproducible_across_manifest_order(tmp_path):
    rows = [
        {"id": scene + str(i), "split": "val", "scene_id": scene}
        for scene, n in [("A", 4), ("B", 2), ("C", 1)]
        for i in range(n)
    ]
    rows.extend({"id": s, "split": s, "scene_id": s} for s in ("train", "test", "novel"))
    expected = ["A0", "B1", "C0", "A2", "B0", "A1", "A3"]
    for ordering in (rows, rows[::-1]):
        for n in (4, 7, 12):
            assert [r["id"] for r in validation(ordering, n)] == expected[:n]
    tasks = tmp_path / "tasks.json"
    for leak in [rows[0], {"id": "unseen", "split": "test", "scene_id": "A"}]:
        tasks.write_text(json.dumps([*rows, leak]))
        with pytest.raises(ValueError):
            rows_for(tasks)


@pytest.mark.parametrize(("key", "value"), [("tasks_sha256", "b" * 64), ("success", 2)])
def test_bc_rejects_wrong_manifest_or_incomplete_set(expert, tmp_path, key, value):
    _, load = expert
    path = tmp_path / "expert-summary.json"
    metadata = json.loads(path.read_text())
    metadata[key] = value
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError):
        load()


def test_checkpoint_selection_uses_validation_success_then_spl(tmp_path, monkeypatch):
    # Exercise the actual selection and save logic with one scalar on CPU.
    tasks, out = tmp_path / "tasks.json", tmp_path / "train"
    splits = ["train", "val", "novel", "test"]
    tasks.write_text(json.dumps([{"scene_id": s, "id": s + "-id", "split": s} for s in splits]))
    monkeypatch.setattr(
        "sys.argv",
        [
            "train",
            "--tasks",
            str(tasks),
            "--out",
            str(out),
            "--method",
            "pear",
            "--steps",
            "3",
            "--validate-every",
            "1",
        ],
    )
    parameter = torch.nn.Parameter(torch.zeros(()))
    policy = SimpleNamespace(counts={}, config={}, trainable={"w": parameter}, state=dict)
    ratings = iter([(0.5, 0.5), (0.6, 0.2), (0.6, 0.3), (0.6, 0.3)])

    def evaluate(policy, rows, *args):
        assert [r["split"] for r in rows] == ["val"]
        rate, spl = next(ratings)
        return {"success": rate, "spl": spl}

    def update(policy, rows, *args):
        assert [r["split"] for r in rows] == ["train"]
        (parameter**2).backward()
        return {"episodes": 1, "tokens": 1}, []

    monkeypatch.setattr(train, "update_grpo", update)
    monkeypatch.setattr(train, "evaluate", evaluate)
    train.run(train.options(), policy)
    best = torch.load(out / "best.pt", map_location="cpu", weights_only=True)
    assert best["step"] == 2 and best["validation_ids"] == ["val-id"]


def test_eval_controls_do_not_leak(tmp_path, monkeypatch):
    from aer_pear import evaluate as module

    args = [
        "eval",
        "--name",
        "full",
        "--panels",
        "novel",
        "--also",
        "no_history",
        "base",
        "no_text",
        "no_guard",
        "--out",
        str(tmp_path / "flight"),
        "--checkpoint",
        str(tmp_path / "ckpt"),
        "--tasks",
        str(tmp_path / "tasks.json"),
    ]
    (tmp_path / "tasks.json").write_text('[{"scene_id":"1","id":"A","split":"novel"}]')
    monkeypatch.setattr("sys.argv", [*args, "--also-stop-bias", "-1"])
    adapter = {"linear.a": torch.tensor(2.0), "linear.b": torch.tensor(4.0)}
    torch.save(
        {"tasks_sha256": module.sha(tmp_path / "tasks.json"), "adapter": adapter}, tmp_path / "ckpt"
    )
    actor = SimpleNamespace(config={"history": 1}, weights=adapter)
    actor.load = lambda weights: setattr(actor, "weights", weights)
    monkeypatch.setattr(module, "verify_server", lambda *args: None)
    monkeypatch.setattr(module, "restore", lambda *a: actor)
    calls = []

    def record(p, rows, *args, out, metadata, guard):
        assert rows[0]["id"] == "A" and p.weights["linear.a"].item() == 2
        assert (metadata["checkpoint_sha256"] is None) == (out.name == "flight-base")
        assert p.stop_bias == (-1 if out.name == "flight-calibrated" else 0)
        calls.append((p.history, p.weights["linear.b"].item(), p.ablation, guard))

    monkeypatch.setattr(module, "evaluate", record)
    module.main()
    assert calls == [
        (1, 4, "none", True),
        (0, 4, "no_history", True),
        (1, 0, "none", True),
        (1, 4, "no_text", True),
        (1, 4, "none", False),
        (1, 4, "none", True),
    ]


def test_simulator_rejects_a_stale_manifest(monkeypatch):
    from aer_pear.loops import verify_server

    monkeypatch.setattr("aer_pear.loops.request", lambda *args: {"tasks_sha256": "loaded"})
    verify_server(8792, "loaded")
    with pytest.raises(ValueError, match="manifest"):
        verify_server(8792, "changed")


def test_reference_reuses_frozen_prefix_and_only_penalizes_actor():
    from aer_pear.policy import Actor, Adapter, Tape

    actor = object.__new__(Actor)
    linear = torch.nn.Linear(2, 2, bias=False).requires_grad_(False)
    with torch.no_grad():
        linear.weight.copy_(torch.eye(2))
    layer = Adapter(linear, 1)
    actor.blocks = actor.adapters = [layer]
    actor.lm = SimpleNamespace(norm=torch.nn.Identity())
    actor.model = SimpleNamespace(lm_head=torch.nn.Identity())
    actor.digits = torch.arange(2)
    tape = Tape(
        torch.tensor([[[1.0, 0.0]]]), [{}], actions=torch.tensor([0]), inverse=torch.tensor([0])
    )
    initial = actor.reference(tape, 1.0)
    with torch.no_grad():
        layer.a.fill_(1)
        layer.b[0].fill_(2)
    tape.sampler = actor._suffix(tape, 1.0)[1].detach().exp()
    torch.testing.assert_close(actor.reference(tape, 1.0), initial)
    loss, drift, penalty = actor.loss(tape, torch.zeros(1), anchor=0.2)
    assert layer.enabled and drift.item() < 1e-5 and penalty > 0 and not penalty.requires_grad
    torch.testing.assert_close(loss, 0.2 * penalty)
    loss.backward()
    assert layer.b.grad[0] > 0 and layer.b.grad[1] < 0 and linear.weight.grad is None


def test_flat_reward_budget_records_no_update(monkeypatch):
    task = {"id": "flat"}

    def rollout(*args, **kwargs):
        obs = [{"reward": 0.0, "reason": "turn_limit", "metrics": {"success": False}}] * 2
        return obs, [[], []], ["same", "same"], []

    monkeypatch.setattr(train, "rollout", rollout)
    args = SimpleNamespace(
        draws=2,
        groups=1,
        batch=2,
        port=1,
        temp=1.0,
        limit=10,
        easy_steps=0,
        resample_limit=3,
        reward="binary",
    )
    with pytest.raises(train.NoRewardSpread) as exc:
        train.update_grpo(SimpleNamespace(device="cpu"), [task], random.Random(3), args, 1)
    assert len(exc.value.trials) == 3 and not any(t["accepted"] for t in exc.value.trials)
