"""Export the published or fine-tuned 22–16–GRU–4 actor as a float-only C++ header."""

import argparse
from pathlib import Path

import numpy as np

from .official.weights import LAYERS, tensor_digest


def load_parameters(model):
    """Accept a trained actor with exactly the original architecture and FP32 dtype."""
    with np.load(model, allow_pickle=False) as archive:
        if len(archive.files) != len(LAYERS):
            raise ValueError("Expected only the nine RAPTOR arrays")
        params = dict(archive)
    tensor_digest(params)
    return params


def _array(name, x):
    # Nine significant decimal digits suffice to recover each binary32 value.
    f = [f"{float(v):.8e}f" for v in x.ravel()]
    rows = ["    " + ", ".join(f[i : i + 6]) + "," for i in range(0, len(f), 6)]
    return f"static constexpr float {name}[{x.size}] = {{\n" + "\n".join(rows) + "\n};\n"


_PREFIX = """#pragma once
#include <math.h>

// Input and motor order follow RAPTOR. Supply one distinct GRU state per vehicle.
// step() commits one native update and returns a raw, unbounded four-vector.
namespace cf_policy {
constexpr int observation_size = 22;
constexpr int hidden_size = 16;
constexpr int action_size = 4;
namespace detail {
"""

_BODY = """
inline float dot(const float *w, const float *x, int size) {
    float value = 0.0f;
    for (int j = 0; j < size; ++j) { value += w[j] * x[j]; }
    return value;
}

inline float gate(int row, const float *features, const float *hidden) {
    const float hr = dot(gru_weight_hh + row * hidden_size, hidden, hidden_size);
    const float ir = dot(gru_weight_ih + row * hidden_size, features, hidden_size);
    const float a = hr + ir + gru_bias_hh[row] + gru_bias_ih[row];
    return 1.0f / (1.0f + expf(-a));
}
}  // namespace detail

inline void reset(float *hidden) {
    for (int i = 0; i < hidden_size; ++i) { hidden[i] = detail::initial_hidden[i]; }
}

inline void step(const float *observation, float *hidden, float *raw_action) {
    using namespace detail;
    float features[hidden_size];
    float next[hidden_size];
    for (int i = 0; i < hidden_size; ++i) {
        const float a = dot(input_weight + i * observation_size, observation, observation_size)
                        + input_bias[i];
        features[i] = a > 0.0f ? a : 0.0f;
    }
    for (int i = 0; i < hidden_size; ++i) {
        const float r = gate(i, features, hidden);
        const float z = gate(i + hidden_size, features, hidden);
        const int row = i + 2 * hidden_size;
        const float hn = dot(gru_weight_hh + row * hidden_size, hidden, hidden_size);
        const float in = dot(gru_weight_ih + row * hidden_size, features, hidden_size);
        const float n = tanhf(r * (hn + gru_bias_hh[row]) + in + gru_bias_ih[row]);
        next[i] = z * hidden[i] + (1.0f - z) * n;
    }
    for (int i = 0; i < hidden_size; ++i) { hidden[i] = next[i]; }
    for (int i = 0; i < action_size; ++i) {
        raw_action[i] = dot(output_weight + i * hidden_size, next, hidden_size) + output_bias[i];
    }
}
}  // namespace cf_policy
"""


def header(params):
    digest = tensor_digest(params)
    arrays = "".join(_array(name, params[name]) for name in LAYERS)
    return f"// RAPTOR tensor SHA-256: {digest}\n" + _PREFIX + arrays + _BODY


def export(model, out):
    out = Path(out)
    if out.resolve() == Path(model).resolve():
        raise ValueError("Use separate paths for the source weights and header")
    content = header(load_parameters(model))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(content, encoding="ascii")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(export(args.model, args.out))
