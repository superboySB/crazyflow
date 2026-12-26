"""Small, explicit JAX pytrees for GeoMonoPlan's training and split inference."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from . import planner

DIM = 48
FRAME = 32
CHANNELS = (12, 20, FRAME, DIM)


def initialize(seed):
    rand = np.random.default_rng(seed)

    def linear(n, m, kernel=None, gain=1.0):
        shape = (n, m) if kernel is None else (kernel, kernel, n, m)
        w = rand.standard_normal(shape).astype("f") * float(gain / np.sqrt(np.prod(shape[:-1])))
        return dict(w=w, b=np.zeros(m, "f"))

    def transformer(d, decoder=False):
        def attention():
            return dict(q=linear(d, d), k=linear(d, d), v=linear(d, d), out=linear(d, d, gain=0.5))

        layer = dict(attn=attention(), up=linear(d, 2 * d), down=linear(2 * d, d, gain=0.5))
        if decoder:
            layer["cross"] = attention()
        return layer

    def resnet(inputs, channels):
        # Two residual blocks per group. The first block of each new group downsamples.
        net = dict(stem=linear(inputs, channels[0], 5))
        for i, out in enumerate(channels):
            for j in range(2):
                incoming = channels[i - 1] if i and not j else out
                block = dict(a=linear(incoming, out, 3), b=linear(out, out, 3, gain=0.5))
                if incoming != out:
                    block["shortcut"] = linear(incoming, out, 1)
                net[f"block{i}{j}"] = block
        return net

    depth = dict(cnn=resnet(1, CHANNELS), project=linear(DIM, DIM, 3))
    rgb = dict(
        cnn=resnet(3, CHANNELS[:-1]),
        pose=linear(7, FRAME, gain=0.4),
        frame=transformer(FRAME),
        fusion=transformer(2 * FRAME),
        reduce=linear(2 * FRAME, FRAME),
        bridge=linear(FRAME, DIM, 3),
        project=linear(DIM, DIM, 3),
    )
    # The learned primitive embeddings start with the angular centres as two coordinates.
    tokens = rand.normal(0, 0.12, (planner.COUNT, 9)).astype("f")
    tokens[:, :2] = np.stack([planner.YAW, planner.PITCH], -1)
    plan = dict(
        tokens=tokens,
        state=linear(18, DIM),
        query=linear(DIM, DIM),
        local=linear(DIM, DIM, gain=0.35),
        decoder=transformer(DIM, True),
        hidden=linear(DIM, DIM),
        head=linear(DIM, 11, gain=0.09),
    )
    plan["head"]["b"][[3, 10]] = [0.8, -0.8]
    return dict(depth=depth, rgb=rgb, plan=plan, auxiliary=linear(DIM, 16))


def transfer(depth):
    """Adapt the pretrained depth stem to three channels; copy matching residual blocks."""
    cnn = {k: v for k, v in depth["cnn"].items() if not k.startswith("block3")}
    first = cnn["stem"]
    cnn["stem"] = dict(w=jnp.repeat(first["w"], 3, 2) / 3, b=first["b"])
    return cnn


def linear(p, x):
    return x @ p["w"] + p["b"]


def conv(p, x, stride=1):
    return (
        jax.lax.conv_general_dilated(
            x, p["w"], (stride, stride), "SAME", dimension_numbers=("NHWC", "HWIO", "NHWC")
        )
        + p["b"]
    )


def norm(x):
    x = x - x.mean(-1, keepdims=True)
    return x * jax.lax.rsqrt((x * x).mean(-1, keepdims=True) + 1e-5)


def cnn(p, x):
    x = conv(p["stem"], x, 2)
    for key, block in sorted(p.items()):
        if key == "stem":
            continue
        stride = 2 if "shortcut" in block else 1
        h = conv(block["a"], jax.nn.silu(norm(x)), stride)
        h = conv(block["b"], jax.nn.silu(norm(h)))
        x = (conv(block["shortcut"], x, 2) if stride == 2 else x) + h
    return norm(x)


def attention(p, x, memory):
    def heads(w, value):
        h = linear(w, value)
        return h.reshape(*h.shape[:2], 4, -1).transpose(0, 2, 1, 3)

    q, k, v = heads(p["q"], x), heads(p["k"], memory), heads(p["v"], memory)
    a = jax.nn.softmax((q @ k.mT) / (q.shape[-1] ** 0.5), -1)
    return linear(p["out"], (a @ v).transpose(0, 2, 1, 3).reshape(x.shape))


def transformer(p, x, memory=None):
    h = norm(x)
    x = x + attention(p["attn"], h, h)
    if memory is not None:
        x = x + attention(p["cross"], norm(x), memory)
    return x + linear(p["down"], jax.nn.gelu(linear(p["up"], norm(x))))


def position(tokens, dim):
    phase = np.arange(tokens)[:, None] * 10000.0 ** (-np.arange(0, dim, 2) / dim)
    return np.stack((np.sin(phase), np.cos(phase)), -1).reshape(tokens, dim).astype("f")


def teacher(p, depth):
    features = cnn(p["cnn"], (depth[..., None] / 6) - 0.5)
    return norm(conv(p["project"], features).reshape(len(depth), 15, DIM))


def encode(p, image):
    return cnn(p["cnn"], 2 * image - 1).reshape(len(image), 60, FRAME)


def fuse(p, previous, current, pose):
    batch = len(pose)
    pose = jnp.asarray(pose).at[:, :4].set(jnp.where(pose[:, 3:4] < 0, -pose[:, :4], pose[:, :4]))
    x = jnp.stack((previous, current), 1) + linear(p["pose"], pose)[:, None, None]
    x = transformer(p["frame"], x.reshape(2 * batch, 60, FRAME) + position(60, FRAME))
    x = x.reshape(batch, 2, 60, FRAME).transpose(0, 2, 1, 3).reshape(batch, 60, 2 * FRAME)
    x = linear(p["reduce"], transformer(p["fusion"], x))
    x = conv(p["bridge"], x.reshape(batch, 6, 10, FRAME), 2)
    return norm(conv(p["project"], jax.nn.silu(x)).reshape(batch, 15, DIM))


def student(p, images, pose):
    x = encode(p, images.reshape(-1, *images.shape[2:])).reshape(len(pose), 2, 60, FRAME)
    return fuse(p, x[:, 0], x[:, 1], pose)


def predict(p, features, obs):
    shape = (len(obs), planner.COUNT, 9)
    state = jnp.broadcast_to(planner.normalize(obs)[:, None], shape)
    x = jnp.concatenate((state, jnp.broadcast_to(p["tokens"], shape)), -1)
    q = linear(p["query"], jax.nn.silu(linear(p["state"], x)))
    # Local (aligned cell) skip plus global cross-attention to every planning token.
    q = 2 * q + linear(p["local"], features)
    y = transformer(p["decoder"], q, features + position(planner.COUNT, DIM))
    return linear(p["head"], jax.nn.silu(linear(p["hidden"], norm(y))))


def supervision(auxiliary, features, target, depth, depth_weight):
    cosine = 1 - jnp.mean(
        jnp.sum(features * target, -1) / (planner.norm(features) * planner.norm(target))
    )
    delta = jnp.abs(features - target)
    absolute = jnp.mean(jnp.where(delta < 1, 0.5 * delta**2, delta - 0.5))
    # Predict 4x4 depths per planning token -> 12x20. Use area targets, in 12 m units.
    pred = jax.nn.sigmoid(linear(auxiliary, features))
    pred = pred.reshape(-1, 3, 5, 4, 4).transpose(0, 1, 3, 2, 4).reshape(-1, 12, 20)
    truth = depth.reshape(-1, 12, 4, 20, 4).mean((2, 4)) / 12

    def relative(d):
        return d / jnp.maximum(1e-5, d.mean((1, 2), keepdims=True))

    rel_error = jnp.abs(relative(pred) - relative(truth)).mean()
    abs_error = jnp.abs(pred - truth).mean()
    return (
        cosine + absolute + depth_weight * (rel_error + abs_error),
        dict(cosine=cosine, huber=absolute, relative=rel_error, mae_m=12 * abs_error),
    )


def save(path, params):
    def flatten(tree, prefix=""):
        for key, v in tree.items():
            if isinstance(v, dict):
                yield from flatten(v, prefix + key + "/")
            else:
                yield prefix + key, np.asarray(v)

    path = Path(path)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **dict(flatten(params)))
    tmp.replace(path)


def load(path, keys=None):
    params = {}
    with np.load(path, allow_pickle=False) as archive:
        for key in archive:
            node = params
            *prefix, leaf = key.split("/")
            for name in prefix:
                node = node.setdefault(name, {})
            node[leaf] = jnp.asarray(archive[key])
    if keys is not None:
        template = initialize(0)
        template = {k: template[k] for k in keys}
        if jax.tree.structure(params) != jax.tree.structure(template):
            raise ValueError(f"{path} must contain the expected {sorted(keys)} parameter trees")
        for value, reference in zip(jax.tree.leaves(params), jax.tree.leaves(template)):
            if value.shape != reference.shape or not np.isfinite(np.asarray(value)).all():
                raise ValueError(f"{path} contains non-finite or incompatible weights")
    return params
