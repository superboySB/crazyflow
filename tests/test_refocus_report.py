"""Check reset fingerprints, complete triples, policy bindings, and clustered intervals."""

import json

import pytest

from scripts import summarize_refocus as audit


def fixture(standard=False):
    folder = audit.ROOT / "reports/detours"
    row = audit.read(next(folder.glob("*__short0.json")))
    if standard:
        row["cases_sha256"] = "benchmark"
    b = row["binding"]
    d = {"tof_sha256": b["tof_sha256"], "models": {}}
    if standard:
        key = [row["instruction"], row["poses"][0], row["seed"], row["floor_y_m"]]
    else:
        key = [row["scene"], row["episode"], row["instruction"], row["seed"], row["poses"][0]]
    ref = {
        "tasks": [(row["scene"], row["episode"])],
        "cases": row["cases_sha256"],
        "starts": audit.fingerprint([audit.fingerprint(key)] * 3),
    }
    return row, d, ref


def write(folder, row, seed):
    row["policy"] = f"demo{seed}"
    row["binding"].update(seed=seed, kind=f"wp-net-{seed}", checkpoint_sha256=str(seed) * 64)
    name = (row["scene"] + "-" if row["cases_sha256"] == "benchmark" else "") + row["episode"]
    path = folder / (name + "__" + row["policy"] + ".json")
    path.write_text(json.dumps(row))


@pytest.mark.parametrize("standard", [True, False])
def test_flight_order_and_missing_seed(tmp_path, standard):
    row, data, ref = fixture(standard)
    for seed in [2, 0]:
        write(tmp_path, row, seed)
    with pytest.raises(ValueError, match="Incomplete demo: 1 missing"):
        audit.collect([tmp_path], ref, data)
    write(tmp_path, row, 1)
    result = audit.collect([tmp_path], ref, data)
    assert result["runs"]["demo"]["outcomes"] == "SSS"
    assert [m["seed"] for m in data["models"]["demo"]] == [0, 1, 2]
    with pytest.raises(ValueError, match="Duplicate flight"):
        audit.collect([tmp_path, tmp_path], ref, data)
    row["seed"] += 1
    write(tmp_path, row, 1)
    with pytest.raises(ValueError, match="Changed task seeds"):
        audit.collect([tmp_path], ref, data)


def test_reject_malformed_binding_and_stop():
    row, data, _ = fixture()
    b = row["binding"]
    with pytest.raises(ValueError, match="training seed"):
        audit.model("run1", b, data["tof_sha256"], b["text_sha256"])
    b["direct"] = True
    with pytest.raises(ValueError, match="controller"):
        audit.model("run0", b, data["tof_sha256"], b["text_sha256"])
    row["stop_probabilities"][-1] = 0.1
    with pytest.raises(ValueError, match="STOP sequence"):
        audit.record(row, False)


def test_suites_paired_with_original_room_bootstrap():
    data = {"panels": {}, "models": {}}
    d = audit.read(audit.ROOT / "reports/detours.json")
    data.update(tof_sha256=d["assets"]["tof"], text_sha256=d["text_sha256"])
    for selector, standard in [("standard", True), ("detours", False)]:
        ref = audit.reference(standard)
        panel = data["panels"][selector] = {"reference_sha256": audit.fingerprint(ref), "runs": {}}
        for label, group, method in [
            ("pairj", "short-jepa", "metric_jepa"),
            ("pairb", "short-bc", "metric_bc"),
        ]:
            data["models"][label] = [
                {
                    "seed": seed,
                    "epoch": 1,
                    "fusion": "legacy",
                    "upper": method,
                    "checkpoint_sha256": audit.fingerprint([label, seed]),
                }
                for seed in range(3)
            ]
            panel["runs"][label] = {**ref["runs"][group], "starts": ref["starts"]}
    data["extra_pairs"] = [["pairj", "missing"]]
    with pytest.raises(ValueError, match="No joint evaluation"):
        audit.validate(data)
    data["extra_pairs"] = [["pairb", "pairj"]]
    stats = audit.validate(data)
    assert stats["standard"]["paired"]["pairb vs pairj"]["delta_pp"] == -3.609
    for panel in ("all", "visible"):
        assert (
            stats[panel]["paired"]["pairj vs pairb"]
            == d["statistics"][panel]["paired"]["short-jepa vs short-bc"]
        )
        assert stats[panel]["paired"]["pairj vs short-jepa"]["ci95_pp"] == [0.0, 0.0]
    assert stats["standard"]["paired"]["pairj vs pairb"]["delta_pp"] == 3.609
    assert stats["standard"]["totals"]["pairj"]["success_by_seed"] == [131, 132, 135]
    data["models"]["pairb"][1]["fusion"] = "other"
    with pytest.raises(ValueError, match="Inconsistent seeds"):
        audit.validate(data)


def test_resampled_cases_separation_and_metadata():
    ref = audit.challenge()
    assert len(ref["tasks"]) == 29
    assert len({s for s, _ in ref["tasks"]}) == 16
    assert sum(ref["visible"]) == 4


def test_deployed_weights_match_published_triples():
    data = audit.read(audit.REPORT)
    audit.published(data)
    data["models"]["guj"][0]["fusion"] = "slide"
    with pytest.raises(ValueError, match="training, weights or fusion"):
        audit.published(data)
