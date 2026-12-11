"""Differentiable SO(3) helpers. Quaternions are body-to-world, xyzw throughout."""

from __future__ import annotations

import jax.numpy as jnp


def safe_norm(x, axis=-1, keepdims=False, eps=1e-8):
    """Euclidean norm with a zero derivative inside a tiny neighbourhood of zero."""
    return jnp.sqrt(jnp.maximum(jnp.sum(jnp.square(x), axis=axis, keepdims=keepdims), eps**2))


def normalize_quat(q):
    return q / safe_norm(q, keepdims=True)


def quat_conj(q):
    return q * jnp.array([-1.0, -1.0, -1.0, 1.0], dtype=q.dtype)


def quat_mul(q, r):
    v, w, u, z = q[..., :3], q[..., 3:4], r[..., :3], r[..., 3:4]
    return jnp.concatenate(
        (w * u + z * v + jnp.cross(v, u), w * z - jnp.sum(v * u, axis=-1, keepdims=True)), -1
    )


def quat_to_mat(q):
    x, y, z, w = jnp.moveaxis(normalize_quat(q), -1, 0)
    values = (
        1 - 2 * (y * y + z * z),
        2 * (x * y - z * w),
        2 * (x * z + y * w),
        2 * (x * y + z * w),
        1 - 2 * (x * x + z * z),
        2 * (y * z - x * w),
        2 * (x * z - y * w),
        2 * (y * z + x * w),
        1 - 2 * (x * x + y * y),
    )
    return jnp.stack(values, -1).reshape(q.shape[:-1] + (3, 3))


def rotvec_to_quat(v):
    t2 = jnp.sum(v * v, -1, keepdims=True)
    # Bound *both* branches: autodiff evaluates the derivatives of jnp.where's
    # operands, so an unselected sin(t)/t at t=0 would still poison BPTT.
    t = jnp.sqrt(jnp.maximum(t2, 1e-12))
    scale = jnp.where(t2 < 1e-6, 0.5 - t2 / 48 + t2 * t2 / 3840, jnp.sin(0.5 * t) / t)
    w = jnp.where(t2 < 1e-6, 1 - t2 / 8 + t2 * t2 / 384, jnp.cos(0.5 * t))
    return normalize_quat(jnp.concatenate((scale * v, w), -1))


def quat_to_rotvec(q):
    q = normalize_quat(q)
    q = jnp.where(q[..., 3:4] < 0, -q, q)
    v, w = q[..., :3], q[..., 3:4]
    n2 = jnp.sum(v * v, -1, keepdims=True)
    n = jnp.sqrt(jnp.maximum(n2, 1e-12))
    angle = 2 * jnp.arctan2(n, jnp.maximum(w, 1e-8))
    scale = jnp.where(n2 < 1e-6, 2 + n2 / 3 + 3 * n2 * n2 / 20, angle / n)
    return scale * v


def so3_exp(v):
    return quat_to_mat(rotvec_to_quat(v))


def so3_log(R):
    """Matrix logarithm with stable identity derivatives and a pi-angle branch."""
    v = (
        jnp.stack(
            (R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]),
            -1,
        )
        / 2
    )
    s = safe_norm(v)
    c = jnp.clip((jnp.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1, 1)
    theta = jnp.arctan2(s, c)
    regular = v * (theta / s)[..., None]
    small = v * (1 + s[..., None] ** 2 / 6)
    # Close to pi, recover the axis from R+I. This is only a geometric
    # singularity at exactly pi, outside the training/reset neighbourhood.
    diag = jnp.diagonal(R, axis1=-2, axis2=-1)
    idx = jnp.argmax(diag, -1)
    eye = jnp.eye(3, dtype=R.dtype)
    column = jnp.take_along_axis(R + eye, idx[..., None, None], axis=-1)[..., 0]
    axis = column / safe_norm(column, keepdims=True)
    near_pi = axis * theta[..., None]
    return jnp.where(
        (c < -0.9999)[..., None], near_pi, jnp.where((c > 0.9999)[..., None], small, regular)
    )


def rotation_angle(q, r):
    return safe_norm(quat_to_rotvec(quat_mul(quat_conj(q), r)))


def rotation_angle_sq(q, r):
    v = quat_to_rotvec(quat_mul(quat_conj(q), r))
    return jnp.sum(v * v, -1)


def mat_to_6d(R):
    """Official NDM layout: first two columns flattened in row-major order."""
    return R[..., :, :2].reshape(R.shape[:-2] + (6,))
