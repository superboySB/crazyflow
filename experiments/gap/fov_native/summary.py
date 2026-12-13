"""Pack per-flight records, verify model and scene pairing, and report success contrasts."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BUNDLE = HERE.parent / "followup/evidence/specialist.npz"
POOLS = {
    "pilot": (660013, 4, (), (40, 32, 24), ("raw", "old")),
    "confirm": (811611, 32, range(321, 327), (40, 32), ("raw", "old")),
    "replica": (921759, 64, range(331, 337), (40, 32), ("raw",)),
    "initial87": (935713, 32, range(321, 327), (87,), ("raw",)),
    "long87": (946801, 64, range(341, 347), (87,), ("raw",)),
    "native87": (946801, 64, range(351, 357), (87,), ("raw",)),
    "future87": (946801, 64, range(351, 357), (87,), ("raw",)),
}
OUTCOMES = (
    "success", "collision", "passed", "grounded", "valid", "margin", "event_tick",
    "event_frame", "first_overlap", "trace",
)


def design(pool):
    base, count, seeds, widths, controls = POOLS[pool]
    settings = [(80, "wide", 0)]
    modes = ("v", "h", "vh")
    if pool in ("native87", "future87"):
        modes += ("b",)
    if pool == "future87":
        modes += ("ctrl", "vf", "nof", "f")
    for width in widths:
        settings.extend((width, mode, 0) for mode in controls)
        settings.extend((width, mode, seed) for mode in modes for seed in seeds)
    return range(base, base + count), settings


def pack(folder, pool):
    keys, settings = design(pool)
    assert len(list(folder.glob("w*.npz"))) == len(keys) * len(settings)
    shared = {}
    packed = {field: [] for field in OUTCOMES}
    hashes = []
    for width, mode, seed in settings:
        records = []
        for key in keys:
            with np.load(folder / f"w{width}-{mode}-{seed}-{key}.npz") as f:
                row = dict(f)
            assert (row["width"], row["mode"], row["seed"]) == (width, mode, seed)
            assert not row["reference"] and row["key"] == key
            assert row["success"].shape == (16,)
            records.append(row)
        digest, = {str(row["sha256"]) for row in records}
        hashes.append(digest)
        for field in ("initial", "roll", "first", "q0", *OUTCOMES):
            values = np.concatenate([r[field] for r in records])
            if field in OUTCOMES:
                packed[field].append(values)
            else:
                name = f"{field}_{width}" if field in ("first", "q0") else field
                np.testing.assert_array_equal(shared.setdefault(name, values), values)
    widths, modes, seeds = zip(*settings, strict=True)
    return dict(
        **shared, **{k: np.stack(v) for k, v in packed.items()},
        widths=np.asarray(widths), modes=np.asarray(modes), seeds=np.asarray(seeds),
        keys=np.repeat(keys, 16), sha256=np.asarray(hashes),
    )


def verify(data, pool, weights):
    keys, settings = design(pool)
    np.testing.assert_array_equal(data["keys"], np.repeat(keys, 16))
    assert list(zip(data["widths"], data["modes"], data["seeds"], strict=True)) == settings
    assert data["success"].shape == (len(settings), len(keys) * 16)
    assert data["trace"].shape == (*data["success"].shape, 32, 2)
    assert data["valid"].all()
    assert (data["trace"][..., 0] <= data["trace"][..., 1]).all()
    assert np.isfinite(data["initial"]).all() and np.isfinite(data["roll"]).all()
    assert np.isfinite(data["margin"][data["first_overlap"] > 0]).all()
    np.testing.assert_array_equal(
        data["success"], data["passed"] & ~data["collision"] & ~data["grounded"]
    )
    for index, (width, mode, seed) in enumerate(settings):
        model = weights / f"seed{seed}-{mode}.npz" if seed else BUNDLE
        if data["sha256"][index] != hashlib.sha256(model.read_bytes()).hexdigest():
            raise ValueError(f"Different weights for {model}")
        assert np.isfinite(data[f"q0_{width}"]).all()


def counts(d, ids):
    y = d["success"][ids]
    edge = d["trace"][ids, ..., 0] > 0.10 * 255
    blank = d["trace"][ids, ..., 1] <= 0.03 * 255
    gate = edge | blank
    overlap = d["first_overlap"][ids]
    before = np.arange(32) * 6 + 4 < overlap[..., None]
    first = np.argmax(gate, axis=-1)[gate.any(-1)]
    margins = d["margin"][ids][overlap > 0]
    return dict(
        n=y.size, success=int(y.sum()), per_seed=y.sum(1).tolist(),
        collisions=int(d["collision"][ids].sum()), no_overlap=int((overlap < 0).sum()),
        margin_mm_median=round(float(np.median(margins)) * 1000, 4),
        gate0=int(gate[..., 0].sum()), median_first_gate=float(np.median(first)),
        pre_frames=int(before.sum()), edge_frames=int((edge & before).sum()),
        dark_frames=int((blank & before).sum()), edge_flights=int((edge & before).any(-1).sum()),
        dark_flights=int((blank & before).any(-1).sum()),
    )


def compare(success):
    """Crossed bootstrap. Resample training seeds and independent scenes in pairs."""
    rng = np.random.default_rng(37422)
    n, m = success["v"].shape
    sw = rng.multinomial(n, np.full(n, 1 / n), size=20000)
    ew = rng.multinomial(m, np.full(m, 1 / m), size=20000)
    results = {}
    contrasts = [("vh", "v"), ("h", "v"), ("vh", "h")]
    contrasts += [(model, baseline) for model in ("v", "h", "vh") for baseline in ("raw", "old") if baseline in success]
    if "b" in success:
        contrasts.extend([("b", "raw"), ("v", "b"), ("h", "b"), ("vh", "b")])
    if "vf" in success:
        contrasts = [
            ("vf", "ctrl"), ("vf", "nof"), ("f", "h"), ("f", "ctrl"), ("ctrl", "v"),
            ("vf", "vh"), ("vf", "v"), ("vf", "raw"), ("nof", "ctrl"),
        ]
    for model, baseline in contrasts:
        delta = success[model].astype(np.int32) - success[baseline]
        resampled = np.einsum("ij,ij->i", sw @ delta, ew) * (100 / (n * m))
        results[f"{model}-{baseline}"] = dict(
            diff_pp=round(float(delta.mean() * 100), 4),
            ci95_pp=np.round(np.quantile(resampled, [0.025, 0.975]), 4).tolist(),
            wins=int((delta > 0).sum()), losses=int((delta < 0).sum()),
            positive_seeds=int((delta.sum(1) > 0).sum()),
        )
    return results


def cases(d, width, success):
    raw = success["raw"][0]
    failed = ~raw.copy()
    if "old" in success:
        failed &= ~success["old"][0]
    result = {"all_narrow_controls_failed": int(failed.sum())}
    for mode, y in success.items():
        if mode in ("raw", "old"):
            continue
        result[mode] = dict(
            all_seeds_rescued=int((failed & y.all(0)).sum()),
            any_seed_rescued=int((failed & y.any(0)).sum()),
            all_seeds_lost_from_raw=int((raw & ~y.any(0)).sum()),
        )

    def describe(idx):
        row = dict(key=int(d["keys"][idx]), index=int(idx % 16))
        for mode in ("wide", *success):
            measure = 80 if mode == "wide" else width
            ids = (d["widths"] == measure) & (d["modes"] == mode)
            row[mode] = dict(
                success=int(d["success"][ids, idx].sum()),
                margin_mm=[round(float(v) * 1000, 4) for v in d["margin"][ids, idx]],
            )
        return row

    result["first_scene"] = describe(0)
    focus = success["vf" if "vf" in success else "h"]
    for label, mask in [
        ("first_rescue", failed & focus.all(0)),
        ("first_regression", raw & ~focus.any(0)),
    ]:
        if mask.any():
            result[label] = describe(np.flatnonzero(mask)[0])
    return result


def report(d, pool):
    result = {}
    for width in dict.fromkeys(d["widths"].tolist()):
        summary, success = {}, {}
        for mode in dict.fromkeys(d["modes"][d["widths"] == width].tolist()):
            ids = (d["widths"] == width) & (d["modes"] == mode)
            summary[mode] = counts(d, ids)
            success[mode] = d["success"][ids]
        if pool != "pilot" and width != 80:
            summary["paired"] = compare(success)
            summary["cases"] = cases(d, width, success)
        result[f"w{width}"] = summary
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive", type=Path, default=HERE / "evidence")
    ap.add_argument("--weights", type=Path, default=HERE.parent / "fov/weights")
    ap.add_argument("--pack", type=Path, nargs="+", help="Raw directories in pool order")
    ap.add_argument("--pools", choices=POOLS, nargs="+", default=["pilot", "confirm", "replica"])
    args = ap.parse_args()
    if args.pack:
        if len(args.pools) != len(args.pack):
            ap.error("Expected one raw directory per pool")
        args.archive.mkdir(parents=True, exist_ok=True)
    results = {}
    for i, tag in enumerate(args.pools):
        archive = args.archive / f"{tag}.npz"
        if args.pack:
            data = pack(args.pack[i], tag)
            verify(data, tag, args.weights)
            with archive.open("xb") as fp:
                np.savez_compressed(fp, **data)
        with np.load(archive) as f:
            data = dict(f)
        verify(data, tag, args.weights)
        results[tag] = report(data, tag)
    if "long87" in results and "native87" in results:
        with np.load(args.archive / "long87.npz") as original, np.load(
            args.archive / "native87.npz"
        ) as native:
            for field in ("keys", "initial", "roll", "first_80", "first_87", "q0_80", "q0_87"):
                np.testing.assert_array_equal(original[field], native[field])
            for field in OUTCOMES:
                np.testing.assert_array_equal(original[field][:2], native[field][:2])
    if "future87" in results:
        with np.load(args.archive / "native87.npz") as original, np.load(
            args.archive / "future87.npz"
        ) as future:
            n = len(design("native87")[1])
            for field in original.files:
                result = future[field]
                if field in (*OUTCOMES, "modes", "seeds", "widths", "sha256"):
                    result = result[:n]
                np.testing.assert_array_equal(original[field], result)
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
