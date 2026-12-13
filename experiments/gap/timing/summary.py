"""Recompute paired counts, trigger timing and strict upper bounds from compact traces."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TICKS = 6
WAIT = 4
HORIZON = 32 * TICKS
NEVER = HORIZON + 1
CLOCK = np.arange(32)[None] * TICKS


def frames(packed: np.ndarray) -> np.ndarray:
    """Unpack one 32-bit chronological decision mask per episode."""
    return np.unpackbits(packed, axis=-1, bitorder="little").astype(bool)


def first(mask: np.ndarray) -> np.ndarray:
    """Time of the sampled frame, in elapsed physics ticks."""
    return np.where(mask.any(1), mask.argmax(1) * TICKS, NEVER)


def percentiles(x: np.ndarray) -> list:
    """Report the 5th, 50th and 95th percentiles over the selected episodes."""
    return np.round(np.percentile(x.astype(float), [5, 50, 95]), 3).tolist() if len(x) else []


def stop(d: dict) -> np.ndarray:
    """First irreversible failure, or a sentinel later than the horizon."""
    return np.minimum.reduce([np.where(d[k] > 0, d[k], NEVER) for k in ("hit", "ground")])


def recovered(cut: np.ndarray, full: np.ndarray, end: np.ndarray) -> np.ndarray:
    """A later return to a full view, before collision, grounding or eye passage."""
    return (full & (CLOCK > first(cut)[:, None]) & (CLOCK < end[:, None])).any(1)


def timing(d: dict, cut: np.ndarray, full: np.ndarray) -> dict:
    """Bound rescues without requiring any assumptions about learned corrective actions."""
    sample = first(cut)
    possible = sample + WAIT + 1
    seen = sample < NEVER
    where = np.flatnonzero(seen)
    idx = where, sample[seen] // TICKS
    overlap = d["overlap"]
    hit = d["hit"]
    collided = hit > 0
    early = collided & seen & (hit < possible)
    # Even a perfect intervention must start before the terminal event and
    # must change a tick no later than that event. The converse is not guaranteed.
    failed = ~d["success"]
    opportunity = failed & seen & (possible <= np.minimum(stop(d), HORIZON))
    upper = int(opportunity.sum())
    angle = np.abs(d["pitch_deg"][idx].astype(float))
    remaining = overlap[seen] - sample[seen]
    assert not np.any(opportunity & early)
    return dict(
        any_partial=int(seen.sum()),
        partial_frames=int(cut.sum()),
        temporary_before_failure=int(recovered(cut, full, stop(d)).sum()),
        temporary_before_eye_pass=int(recovered(cut, full, np.full(len(hit), NEVER)).sum()),
        partial_before_overlap=int((sample < overlap).sum()),
        partial_before_failure=int((seen & (sample < stop(d))).sum()),
        frame_tick_minus_overlap_histogram={
            str(tick): int((-remaining == tick).sum()) for tick in np.unique(-remaining)
        },
        effect_by_overlap=int((possible <= overlap).sum()),
        effect_strictly_before_overlap=int((possible < overlap).sum()),
        first_tick_q=percentiles(sample[seen]),
        lead_to_overlap_ticks_q=percentiles(remaining),
        lead_to_overlap_max=int(remaining.max()),
        distance_mm_q=percentiles(d["distance_mm"][idx]),
        distance_mm_max=int(d["distance_mm"][idx].max()),
        abs_pitch_deg_q=percentiles(angle),
        abs_pitch_deg_max=round(float(angle.max()), 3),
        collision_no_cue=int((collided & ~seen).sum()),
        collision_at_or_before_frame=int((collided & seen & (hit <= sample)).sum()),
        collision_during_wait=int(((hit > sample) & (hit < possible)).sum()),
        collision_before_effect_had_cue=int(early.sum()),
        collision_with_time=int((collided & (hit >= possible)).sum()),
        failures_without_cue=int((failed & ~seen).sum()),
        upper_rescues=upper,
        upper_if_one_decision_later=int(
            (failed & seen & (possible + TICKS <= np.minimum(stop(d), HORIZON))).sum()
        ),
        upper_if_two_decisions_later=int(
            (failed & seen & (possible + 2 * TICKS <= np.minimum(stop(d), HORIZON))).sum()
        ),
        upper_pp=round(100 * upper / len(hit), 4),
        success_upper=int(d["success"].sum()) + upper,
    )


def arm(d: dict, name: str, cue: np.ndarray) -> dict:
    """Validate the paired intervention and test that every rescue was causally possible."""
    old, new = d["success"], d[name + "_success"]
    events = frames(d[name + "_use"])
    t = first(events)
    np.testing.assert_array_equal(t, first(cue))
    changed = d[name + "_first_action_change"]
    pose = d[name + "_first_pose_change"]
    assert np.all((changed < 0) | (changed * TICKS >= t))
    assert np.all((pose < 0) | (pose >= t + WAIT + 1))
    assert np.all((pose < 0) | ((changed >= 0) & (pose >= changed * TICKS + WAIT + 1)))
    rescued = ~old & new
    assert not np.any(rescued & (t + WAIT + 1 > np.minimum(stop(d), HORIZON)))
    assert not np.any((old != new) & (pose < 0))
    if name.endswith("_once"):
        assert events.sum(1).max() <= 1
    return dict(
        success=int(new.sum()),
        gained=int(rescued.sum()),
        lost=int((old & ~new).sum()),
        changed_decisions=int(events.sum()),
        triggered=int(events.any(1).sum()),
        first_pose_difference_tick5=int((pose == t + WAIT + 1).sum()),
        delta_pp=round(100 * (int(new.sum()) - int(old.sum())) / len(old), 4),
    )


def base(d: dict, band: str) -> dict:
    """Summarize all definitions including physically clipped and image-only edges."""
    n = len(d["success"])
    np.testing.assert_array_equal(d["expert"], np.full(n, 0 if band == "normal" else 3))
    flag = {k[5:]: frames(v) for k, v in d.items() if k.startswith("bits_")}
    front = ~flag["passed"]
    illuminated = front & ~flag["black"]
    assert np.all(~flag["edge"] | illuminated)
    assert np.all(d["overlap"] > 0)
    assert np.all(d["success"] == (d["passed"] & (stop(d) == NEVER)))
    cues = {k: (flag[k] & illuminated) for k in ["outer", "line", "center", "edge"]}
    angles = np.where(CLOCK < d["overlap"][:, None], np.abs(d["pitch_deg"]), 0).max(1)
    result = dict(
        n=n,
        success=int(d["success"].sum()),
        collision=int((d["hit"] > 0).sum()),
        failure_other=int(((~d["success"]) & (d["hit"] < 0)).sum()),
        expert=int(d["expert"][0]),
        blank_before_camera_pass=int((front & flag["black"]).any(1).sum()),
        overlap_tick_q=percentiles(d["overlap"]),
        hit_tick_q=percentiles(d["hit"][d["hit"] > 0]),
        peak_approach_pitch_q=percentiles(angles),
        peak_approach_pitch_max=float(angles.max()),
        approach_pitch_at_least_20=int((angles >= 20).sum()),
        horizontal_clip=int((flag["outer_h"] & illuminated).any(1).sum()),
        vertical_clip=int((flag["outer_v"] & illuminated).any(1).sum()),
        cues={k: timing(d, m, illuminated & ~flag[k]) for k, m in cues.items()},
        arms={k[:-8]: arm(d, k[:-8], cues[k.split("_")[0]]) for k in d if k.endswith("_success")},
    )
    sensitivity = {}
    for name, m in [
        ("actual", flag["outer"]),
        *((k[6:], frames(v)) for k, v in d.items() if k.startswith("pitch_") and k != "pitch_deg"),
    ]:
        anycut = m & front
        sensitivity[name] = dict(
            any_outside=int(anycut.any(1).sum()),
            outside_before_overlap=int((first(anycut) < d["overlap"]).sum()),
            outside_beyond_250mm=int((anycut & (d["distance_mm"] > 250)).any(1).sum()),
        )
    result["same_pose_camera_pitch"] = sensitivity
    return result


def pitch_tests(d: dict, band: str) -> dict:
    """Analyze the separate initial-attitude stress test, excluding post-terminal recovery."""
    output = {}
    for angle in np.unique(d["initial"]):
        select = d["initial"] == angle
        part, full, dark = [frames(d[k][select]) for k in ("partial", "full", "dark")]
        end = stop(d)[select]
        recovered_view = recovered(part, full, end)
        success = d["success"][select]
        late = recovered_view & full[:, 0]
        assert np.all((part[:, 0].astype(int) + full[:, 0] + dark[:, 0]) == 1)
        assert np.all((~recovered_view) | (d["recovered"][select] >= 0))
        overlap = d["overlap"][select]
        pre = first(part) < np.where(overlap > 0, overlap, end)
        output[str(angle)] = dict(
            n=len(success),
            success=int(success.sum()),
            first_full=int(full[:, 0].sum()),
            first_partial=int(part[:, 0].sum()),
            first_black=int(dark[:, 0].sum()),
            routed_to_nominal=int((d["route"][select] == (0 if band == "normal" else 3)).sum()),
            partial_before_overlap_or_end=int((pre & (first(part) < end)).sum()),
            recovered_before_failure=int(recovered_view.sum()),
            failures_no_chance_if_waiting_for_clip=int(
                ((~success) & (first(part | dark) + WAIT + 1 > np.minimum(end, HORIZON))).sum()
            ),
            full_partial_full_before_failure=int(late.sum()),
            success_after_full_partial_full=int((late & success).sum()),
        )
    return output


def main() -> None:
    """Validate the original checkpoints and summarize the episode evidence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=HERE / "evidence")
    args = parser.parse_args()
    settings = json.loads((args.source / "settings.json").read_text())
    assert (settings["ticks"], settings["delay"]) == (TICKS, WAIT)
    for name, sha in settings["sha256"].items():
        folder = Path("assets") if name == "comparison.npz" else HERE.parent / "native/weights"
        assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == sha
    report = {}
    for band in ("normal", "steep"):
        with np.load(args.source / f"{band}.npz") as f:
            d = dict(f)
        expected = np.repeat(np.arange(settings["batches"]) + settings["seed"], settings["batch"])
        np.testing.assert_array_equal(d["key"], expected)
        stats = base(d, band)
        with np.load(args.source / f"pitch_{band}.npz") as f:
            p = dict(f)
        stats["initial_pitch"] = pitch_tests(p, band)
        mask = p["initial"] == 0
        count = mask.sum()
        np.testing.assert_array_equal(p["seed"][mask], d["key"][:count])
        stats["repeat_0deg"] = dict(
            n=int(count),
            success_changed=int((p["success"][mask] != d["success"][:count]).sum()),
            collision_tick_changed=int((p["hit"][mask] != d["hit"][:count]).sum()),
        )
        archive = args.source / "first_compile.npz"
        if archive.exists():
            with np.load(archive) as f:
                old = f[band + "_success"]
                old_angles = f["pitch_" + band + "_initial"]
                subset = np.isin(p["initial"], np.unique(old_angles))
                np.testing.assert_array_equal(p["initial"][subset], old_angles)
                stats["first_compile"] = dict(
                    success=int(old.sum()),
                    success_changed=int((old != d["success"]).sum()),
                    previous_success_by_arm={
                        k: int(f[k].sum())
                        for k in f
                        if k.startswith(band + "_") and k.endswith("_success")
                    },
                    pitch_success_changed=int(
                        (f["pitch_" + band + "_success"] != p["success"][subset]).sum()
                    ),
                )
        report[band] = stats
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
