"""Fetch and verify only the 83 rooms needed for the PEAR flight benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import runpy
import shutil
import subprocess
import tarfile
import time
import urllib.request
from http.client import IncompleteRead
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError, URLError

from scale_nav.data import load_benchmark, verify_file

REVISION = "40b74e2e83948d76623d17067d7644a46a6d08dc"
SOURCE_TREE = "e617d9347d37712e5f1b7eff017deb2a385be94f6d8851169eccf1d0c7f41268"
PUBLIC = Path(__file__).resolve().parents[1] / "scale_nav/public_scenes.json"

# SHA-256 pins for the 38 rooms outside the official evaluation manifest.
# Labels are original InteriorGS bytes. PLYs are the converted Y-up render inputs.
LABELS = {
    "0007_840137": "a8f5eb89fa7fa6d9dfe8d99b39c7f502e00eaf8b4409d14b8fd2c9bddcd25b10",
    "0032_839877": "2eae90af7e33bf9f894134ee75de15f1d57491bbf461c68ca20efe304d304c7e",
    "0034_839886": "e250ba8020f40efaeaf749251d8c63b7e9a59d97065bf2472592bf5876da6720",
    "0039_839888": "fee6973e27c777d261bbdaf8a6503be397e14b3d67ea6115979a2c10d9904534",
    "0042_839881": "bfcabe8f39461ffaea577f86e0687452bb5981f5a7ca9a6a72616e6b354873be",
    "0044_839926": "b5cc806304794f9014a962306cb73b37c92491c9265469298a60947e6e44d771",
    "0047_839892": "2d0b8c9302b69b0cca39c49d1a87b8beae435b10da81cfc31fd2a13bac56e630",
    "0048_839893": "86cb5f057e99895fa1e020242eea506237c6c0461f0a9cbd72ae5f65cc70eb7d",
    "0086_839945": "168b75384488a10263dcb74c1110587e17dfba985061f7e523498b17c62bcdcc",
    "0093_839966": "824f78edf2b2310bc9065cbacf15227acd797981ebd23cc6510494571bb58c3c",
    "0103_839980": "377a698bd23434fec4428c2f54fe2cd4c64e2bd2ce6c1ea1638100f56830cb27",
    "0104_839982": "a3a21f4a109e9631c95db3e608fc622ac43e290f2991f58cf5513534055c193d",
    "0108_839984": "85631de792cbdbaac29ee6d65854357c20305082d279fa4087b764c1e8e81368",
    "0113_839991": "ee89a15a34397d1af3dfd3369823a118d16f413c2320feeb7726498918008468",
    "0121_840013": "568c6e779c1af1ba0af10617ea0849906944cf4b828fd861e247eeddc8637b74",
    "0122_840008": "394afb3b2d8fe3b9f51214122a7408db18711380d09e53128dbddaa9774f7b89",
    "0123_840023": "b4afb045484c9eb7e61f216c548b6ce3aba55a48c99e5fa1d87caf199d5a1a85",
    "0124_840027": "21aafc10c3ae15fd2461d3327cfe905dfa7a7b8fbf3d9a0cbca84977634d8675",
    "0126_840028": "210c2c0ca07851d3653484cefc1a8604c233f49d215274d7dc1eadc430021deb",
    "0135_840032": "5c12f4b49c2f230a8ca6a5316c50a0293b0db463b10f3d99608885f5a5f8d982",
    "0170_840084": "0dce4bad8aa586896864b9271752101f0d2e7fd96e27bff55cdcd6d21dcc9b5b",
    "0175_840149": "63ac9590056b9d3080e38a094540c12a06cd020a993efcdb03b39b0dc23c78d4",
    "0179_840114": "f2b317039f3f754d782656e3c04b2082f01b52a8afe959b1627476c3985fa881",
    "0191_840178": "45e8c46bc23cfc9ec48a0fb72a420fe5dd7ba74eca9a97b958c13b5ee1d818df",
    "0204_840158": "c3b6e2b3b036408d133b4d166269bc9323464d515277625f711a905182b61d19",
    "0206_840163": "a2344b4b3a69115db7fde2c212562a50dcefe6eda6ce51ec2c0f8636876b6a37",
    "0207_840167": "de072398b8348644a523dd060f0dae097938f4c0bcba43be06ea0b47de5a82b4",
    "0289_840757": "63c211d878d972ff665caefb1515769040bfc122e5b091540aaa62d97e1475be",
    "0393_840188": "c0e95a57a770486072697df228d3da16bb3b45d896461049d10830fbcffac366",
    "0395_840187": "2a6310dadd5518c953d897d93e484d3d381c59516f75a9dfac5893414f7fd505",
    "0399_840130": "02025075c025b7fa16110959e43a4ffd21f83a7d91cc4b78ed51a1708065fb87",
    "0404_840155": "1ffdff194e0c78532357c821156025a252ac655ca122c536b1fb6fbe9d281d7e",
    "0405_840145": "c413ef5cc9305b311e4d6b152d0a72152cbd7cc7092529069a632e99da9661ef",
    "0407_840140": "1f7d52f6bea679a97c916e1e37b7f406c13dc3a3506db94c2d7de3abe5f7d3cd",
    "0408_840112": "161a54fd73b6cdef68419e98f9e8a0713ba4d6287f35533978eff6952d117296",
    "0418_840024": "e426aaccd396a69d56cc039f15777b537bb4a627cc0dcc606af8da61cf9627fd",
    "0425_839987": "18a55d03423c27e19fef80c2fda1afe7f45845a2266e95f982c7dc01d1a46d09",
    "0433_839891": "b9fb17fcd064e091ad33b626e2468ae005e15a5a2b5ff1e6b0da49421160705c",
}
PLYS = {
    "0007_840137": "1bdd1cbb4c2e51054ca97455760abfb5666d27c24d99f07bf75f87212227a17b",
    "0032_839877": "96ee2c845691b83725fd118fa2db68a4bea5b49980ae41e4b6c33155fc993b97",
    "0034_839886": "3a7e14e64b97e51cdcd3c1f5c59467e86fd5893ca7bd1a13bc0274e3963a7558",
    "0039_839888": "4585b1e4ad327673d03657812d712b35ebd8c88ff651fcdaec3334f097bf3f21",
    "0042_839881": "ef04fa1455ee72dc49b93641d0eff4492fff5203dc5bee9b6e846d8307779ee2",
    "0044_839926": "af3abd050f68d66250dba5768d6d0c1839efd989e95165115c32785cf7ffe398",
    "0047_839892": "cf8f0e97fb6331b0f8e89b313b38e995db1b62eef22fc67511fb72e22bcfd952",
    "0048_839893": "3a5e995f76b0e5a7d42772fff663359bbcf58e6ee68c554274484cf0ca035623",
    "0086_839945": "edbc555dc992e01bd673f821fe9f10250a5c46e72beb1fe9880e7d5b0e96891c",
    "0093_839966": "a484e4840ce6aff5480b4bd00e0611cf8003866d07743b290c7977465c4c5248",
    "0103_839980": "259ca830ffa3b1a6a781a84a13b402098e77f1938be3eeba810c4b8ba25ea50c",
    "0104_839982": "60b66c3db8f4a75d47c221e07a9a0b2a83737428d567ba2f701011ae14300c78",
    "0108_839984": "c26a70f68a38cbc21c0ab462bca5864ce919ddc24aba8365c16d4a607da4dc43",
    "0113_839991": "b4e9f3a6cf8c1593513e3c3207c19dae0640cb8879891ee2deada84abd6ac81a",
    "0121_840013": "f5a65350b841a7267ab01b4a764d2179986195d34f62616aa81c2c53f7e1f7e4",
    "0122_840008": "9d8ecece4e8f35949fd2e66a93da3f4276560828f5294810dfb9cd043175f795",
    "0123_840023": "5b3eadae5c45f41b38a39791959d3ff622385becf65268d1411dc29b26e8f5f9",
    "0124_840027": "2c6ba6341804c07bcd0d93f435a82bb99a89b2409e2d082d5715f4e0d81abcbc",
    "0126_840028": "29e840091bd5747c3a74bd7ddcbf4ff9aaeb128f0bb812a8e4951090d23ece81",
    "0135_840032": "0dca6136efea816618333e235aa2d308d6fd0beef04ecc94851d732e0a5cc780",
    "0170_840084": "fe0e3a05a073d58f6e0aef7f29c2878d6dc3605e9011bfb54c82819280f2fcbe",
    "0175_840149": "6b2c6cf3c908d35e7536847d2ca35e711be61740ac50cc7170448d36b6f660be",
    "0179_840114": "dbee661225ee98367ad26d18055d5ea7970eb6bf6c756d5f155d96fe9bff42bd",
    "0191_840178": "a177e27d2bf0aa414c7f3585903fd71d1924410c7e703acc9045b6832ffa203a",
    "0204_840158": "6c95741be926f2c3ba7163f58fba28527a59819416c687e33ab1e709bfdd64f8",
    "0206_840163": "47bb66019929223d68109f01dcc348d3e91dbaaf0b51dfd020667a97b27cd0d7",
    "0207_840167": "115debe10e8705b487bd7889c1bd5b9c44be088f59aedfd3c96f15db4c7eaccd",
    "0289_840757": "6cadb174dcfc39efded0380a2f2099a152d41863f6a8908978d987a0ea18dadc",
    "0393_840188": "5c2563a44b3e68325f54795870ae8f94a38648208d13dd2d7edc03640796e4b2",
    "0395_840187": "ba40422451f30d56bcdd6d5ae4f14ffba77616b9726252870626f8bc228b4765",
    "0399_840130": "44acd68e45b69c659fb0ae3d4fd56d1b1c8c49520b13cffdc83f82ded566e41a",
    "0404_840155": "c9bd9ac30d0aa55ba9fed948711265011040f0e5fb474db5c4534ac9f09fb109",
    "0405_840145": "5dced999c9520e665c58c4e244c4e56c33e975cd660ddff4937477ebcf7dfe97",
    "0407_840140": "5e587bad532563d6fe5c2cb3a28e681a053b27d19001fd426e6cd1cd3f39f400",
    "0408_840112": "32b99a26bd22102d0667975016ad2c83a6386071ae4d0d841648512df4e3511a",
    "0418_840024": "218ff3195968eccda3cce843bfce948c9c825de3c140e63351d8a6fb489c258d",
    "0425_839987": "134685eb86ccea404e812684a7fb6245d9c039985f67395692f1ca02c14cf2b4",
    "0433_839891": "07ddda2766dfd1414d57ea7823211e4a68ae8accc8169bee297fb5ca2871a26d",
}


def download(url: str, path: Path, expected=None, *, gated=False):
    """Stream to the data volume. Never forward an HF bearer token on a redirect."""
    req = urllib.request.Request(url)
    if gated:
        key = Path(os.environ.get("HF_TOKEN_PATH", "/run/secrets/hf"))
        if not key.is_file() or not (words := key.read_text().split()):
            raise ValueError("Set PEAR_HF_FILE to a readable InteriorGS access token file")
        req.add_unredirected_header("Authorization", "Bearer " + words[-1])
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_name(path.name + ".part")
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=120) as response, tmp.open("wb") as out:
                shutil.copyfileobj(response, out)
            if expected:
                verify_file(tmp, expected)
            tmp.replace(path)
            return
        except (HTTPError, URLError, TimeoutError, IncompleteRead, ConnectionError) as exc:
            code = getattr(exc, "code", None)
            if code in (401, 403):
                hint = (
                    "Check InteriorGS approval and token."
                    if gated
                    else "Check access to the file host."
                )
                raise PermissionError(f"HTTP {code} fetching {path.name}. {hint}") from None
            if attempt == 4 or code == 404:
                raise RuntimeError(
                    f"Cannot download {url} ({code or type(exc).__name__})"
                ) from None
            time.sleep(2**attempt)


def source(nav: Path, fetch=False) -> Path:
    """Accept a checkout or release tree only when its unpacked contents match."""
    root = nav / "refs/ScaleNav"
    if fetch and (not root.exists() or not any(root.iterdir())):
        root.mkdir(exist_ok=True, parents=True)
        with TemporaryDirectory(dir=root) as stage:
            archive = Path(stage) / "source.tar.gz"
            download(
                f"https://codeload.github.com/MachEmbodied/ScaleNav/tar.gz/{REVISION}", archive
            )
            with tarfile.open(archive) as bundle:
                bundle.extractall(stage, filter="data")
            extracted = Path(stage) / f"ScaleNav-{REVISION}"
            verify_source(extracted)
            for item in extracted.iterdir():
                item.rename(root / item.name)
    verify_source(root)
    print("Verified ScaleNav", REVISION)
    return root


def verify_source(root: Path):
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        if "__pycache__" in rel.parts or ".git" in rel.parts or not path.is_file():
            continue
        line = f"{rel.as_posix()} {hashlib.sha256(path.read_bytes()).hexdigest()}\n"
        digest.update(line.encode())
    if digest.hexdigest() != SOURCE_TREE:
        raise ValueError(f"Unexpected ScaleNav tree at {root}. Use 'source' in an empty directory.")


def verify_labels(folder: Path):
    for room, sha in LABELS.items():
        verify_file(folder / f"{room}.json", {"sha256": sha})


def prepare(nav: Path, mode: str, sample: bool = False):
    root = source(nav)
    benchmark = load_benchmark(root)
    test = benchmark["assets"]
    upstream = benchmark["upstream"]
    public = json.loads(PUBLIC.read_bytes())
    rooms = public["scenes"]
    if not (
        rooms.keys() == PLYS.keys() == LABELS.keys()
        and len(rooms) == 38
        and len(test) == 45
        and not test.keys() & rooms.keys()
    ):
        raise ValueError("Unexpected scene manifest")

    def asset(repo, name, path, expected):
        if mode != "verify" and not path.exists():
            url = f"https://huggingface.co/datasets/{repo['repo_id']}/resolve/{repo['revision']}/{name}"
            download(url, path, expected, gated=repo is upstream["labels"])
        elif expected:
            verify_file(path, expected)

    labels = upstream["labels"]
    for room, sha in LABELS.items():
        asset(labels, f"{room}/labels.json", nav / f"refs/labels/{room}.json", {"sha256": sha})
    print("Verified 38 InteriorGS label files", flush=True)
    if mode == "labels":
        return

    tools = nav / "cache/scene-tools"
    converter = tools / "node_modules/.bin/splat-transform"
    data = nav / "data"
    interior = data / "interior"
    if mode == "fetch":
        os.environ["PATH"] = (
            str(tools / "node-v22.17.0-linux-x64/bin") + os.pathsep + os.environ["PATH"]
        )
        convert = runpy.run_path(str(root / "scripts/prepare_gs_assets.py"))[
            "reconstruct_runtime_gs"
        ]

    gs = upstream["scenes"]
    mesh = upstream["navmeshes"]
    # Smallest examples of each path: rotated PLY, ScaleNav converter, direct PLY.
    selected = (
        {"0405_840145", "0590_841150", "0184_840116"} if sample else rooms.keys() | test.keys()
    )
    for room in sorted(selected):
        ply = interior / f"scenes/{room}.gs.ply"
        if room in test:
            info = test[room]
            filename = f"{room}.navmesh"
            asset(
                mesh,
                f"{mesh['prefix']}/{filename}",
                interior / "navmeshes" / filename,
                info["navmesh"],
            )
            asset(
                labels, f"{room}/labels.json", interior / f"labels/{room}.json", info["labels.json"]
            )
            expected = info["gs.ply"]
            if mode != "geometry" and room in gs["paths"]:
                asset(gs, f"{gs['paths'][room]}/interior_{room}.gs.ply", ply, expected)
                print("Verified", room, flush=True)
                continue
        else:
            entry = rooms[room]["navmesh"]
            asset(public, entry["path"], data / f"navmeshes/{room}.navmesh", entry)
            expected = {"sha256": PLYS[room]}

        if mode == "geometry":
            print("Verified geometry", room, flush=True)
            continue
        if mode == "fetch" and not ply.exists():
            if not converter.is_file():
                raise FileNotFoundError("Run bash docker/scene-tools.sh /nav/cache/scene-tools")
            ply.parent.mkdir(exist_ok=True, parents=True)
            with TemporaryDirectory(dir=ply.parent) as stage:
                raw = Path(stage) / "3dgs_compressed.ply"
                asset(labels, f"{room}/{raw.name}", raw, None)
                output = Path(stage) / ply.name
                if room in test:
                    convert(
                        raw,
                        output,
                        expected_sha256=expected["sha256"],
                        expected_bytes=expected["bytes"],
                        converter=str(converter),
                    )
                else:
                    subprocess.run([converter, raw, "--rotate", "90,0,0", output], check=True)
                verify_file(output, expected)
                output.replace(ply)
        else:
            verify_file(ply, expected)
        print("Verified", room, flush=True)
    print(
        f"Verified {len(selected)} navmeshes, {38 + len(selected & test.keys())} labels, "
        f"{0 if mode == 'geometry' else len(selected)} PLYs"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("source", "labels", "geometry", "fetch", "verify"))
    parser.add_argument("--nav", type=Path, default=Path("/nav"))
    parser.add_argument(
        "--sample", action="store_true", help="Check three rooms covering all conversion paths"
    )
    args = parser.parse_args()
    if args.sample and args.mode not in {"fetch", "verify"}:
        parser.error("--sample applies to fetch or verify")
    if args.mode == "source":
        source(args.nav, fetch=True)
    else:
        prepare(args.nav, args.mode, args.sample)


if __name__ == "__main__":
    main()
