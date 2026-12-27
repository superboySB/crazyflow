"""Generate a reduced POSIX SITL board and a private RLtools policy header."""

import hashlib
import json
import re
import subprocess
import tarfile
from pathlib import Path

import numpy as np

BLOB = Path("src/modules/mc_raptor/blob")
STAGE = Path("build/px4_sitl_crazyflow/embedded")
KEYS = (
    "input_weight",
    "input_bias",
    "gru_weight_ih",
    "gru_weight_hh",
    "gru_bias_ih",
    "gru_bias_hh",
    "initial_hidden",
    "output_weight",
    "output_bias",
)
SHAPES = ((16, 22), (16,), (48, 16), (48, 16), (48,), (48,), (16,), (4, 16), (4,))
ARRAY = re.compile(r"constexpr float memory\[\] = \{([^}]+)\};")
HEADER_SHA = "a5bdd4c7bc12a17d6d7a5707538a4cfa99f999d652c9fbfa80303413073753ac"
TAR_SHA = "5327c83dc57f094ca1977a2533ebce318645be010e16b9354c96c337cd5c278b"


def write(path: Path, data: bytes) -> None:
    """Avoid rebuilding unchanged inputs on a repeated configure."""
    if not path.exists() or path.read_bytes() != data:
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(data)


def digest(data: bytes) -> str:
    """Return the SHA-256 digest of a build input."""
    return hashlib.sha256(data).hexdigest()


def board() -> None:
    """Select only the components required to run PX4 and mc_raptor."""
    folder = Path("boards/px4/sitl")
    settings = dict(
        PLATFORM_POSIX="y",
        BOARD_ROOT_PATH='"."',
        BOARD_NOLOCKSTEP="y",
        MODULES_SENSORS="y",
        MODULES_MC_RAPTOR="y",
        LIB_RL_TOOLS="y",
        SYSTEMCMDS_PARAM="y",
        SYSTEMCMDS_VER="y",
        SYSTEMCMDS_SHUTDOWN="y",
    )
    for line in (folder / "default.px4board").read_text().splitlines():
        if line.startswith("CONFIG_") and line.endswith("=y"):
            settings.setdefault(line[7:-2], "n")
    text = "".join(f"CONFIG_{k}={v}\n" for k, v in settings.items())
    write(folder / "crazyflow.px4board", text.encode())


def selftest(p: dict[str, np.ndarray], inputs: np.ndarray) -> np.ndarray:
    """Independent NumPy outputs for the embedded module's startup check."""
    h = p["initial_hidden"]
    outputs = []
    for obs in inputs:
        x = np.maximum(obs @ p["input_weight"].T + p["input_bias"], 0)
        u = x @ p["gru_weight_ih"].T + p["gru_bias_ih"]
        v = h @ p["gru_weight_hh"].T + p["gru_bias_hh"]
        gates = 1 / (1 + np.exp(-(u[..., :32] + v[..., :32])))
        reset, update = np.split(gates, 2, axis=-1)
        candidate = np.tanh(u[..., 32:] + reset * v[..., 32:])
        h = update * h + (1 - update) * candidate
        outputs.append(h @ p["output_weight"].T + p["output_bias"])
    return np.stack(outputs)


def embed(model: Path, source: str) -> str:
    """Insert FP32 tensors and independently generated startup test targets."""
    with np.load(model, allow_pickle=False) as archive:
        p = dict(archive)
    if set(p) != set(KEYS):
        raise ValueError(f"Model must contain these nine arrays: {KEYS}")
    for key, shape in zip(KEYS, SHAPES, strict=True):
        data = p[key]
        if data.shape != shape or data.dtype != np.float32 or not np.isfinite(data).all():
            raise ValueError(f"Expected finite float32 {key} {shape}")
    with tarfile.open(BLOB / "policy.tar") as tar:
        inputs = np.frombuffer(tar.extractfile("example/input/data").read(), "<f4").reshape(
            500, 2, 22
        )
    arrays = [p[key] for key in KEYS] + [inputs, selftest(p, inputs)]
    matches = list(ARRAY.finditer(source))
    # Pin the export layout and replace only its float literals, preserving the
    # original tensor shapes, GRU architecture and upstream inference code.
    for match, array in reversed(list(zip(matches, arrays, strict=True))):
        if match[1].count(",") + 1 != array.size or not np.isfinite(array).all():
            raise ValueError("Unexpected RLtools template or unstable network")
        values = ", ".join(float(x).hex() + "f" for x in array.flat)
        source = source[: match.start(1)] + values + source[match.end(1) :]
    sha = digest(model.read_bytes())
    source = re.sub('char name\\[\\] = "[^"]+";', f'char name[] = "crazyflow/{sha[:16]}";', source)
    return re.sub('char commit_hash\\[\\] = "[^"]+";', 'char commit_hash[] = "";', source)


def main() -> None:
    """Verify the source layout and prepare the SITL build directory."""
    board()
    template = (BLOB / "policy.h").read_bytes()
    if digest(template) != HEADER_SHA or digest((BLOB / "policy.tar").read_bytes()) != TAR_SHA:
        raise ValueError("Unexpected foundation policy blob")
    model, header = Path("/input/policy.npz"), Path("/input/policy.hpp")
    generated = embed(model, template.decode()).encode() if model.exists() else template
    write(STAGE / "blob/policy.h", generated)
    if header.exists():
        write(STAGE / "policy.hpp", header.read_bytes())

    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], text=True).strip()

    manifest = {
        "px4": git("rev-parse", "HEAD"),
        "submodules": {
            line.split()[1]: line.split()[0]
            for line in git("submodule", "status").splitlines()
            if line.startswith(" ")
        },
        "policy_tar_sha256": TAR_SHA,
        "compiled_header_sha256": digest(generated),
        "npz_sha256": digest(model.read_bytes()) if model.exists() else None,
        "direct_hpp_sha256": digest(header.read_bytes()) if header.exists() else None,
    }
    write(STAGE / "manifest.json", (json.dumps(manifest, indent=2) + "\n").encode())


if __name__ == "__main__":
    main()
