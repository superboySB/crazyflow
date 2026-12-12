"""JAX pinhole camera for an emissive gap and a pixel-only visual encoder.

The renderer knows the scene. The encoder can equally take a real RGB image.
Axes follow the Crazyflow body convention (+X forward, +Y left, +Z up).
"""

import jax
import jax.numpy as jnp

WIDTH, HEIGHT = 48, 36
HFOV_DEG = 90.0
FOCAL = WIDTH * 0.5  # pixels, square pixels at 90 degrees horizontal FoV
LED_WIDTH = 0.018  # m, entirely outside the clear opening
LED_RGB = (0.15, 0.90, 1.0)
FEATURE_DIM = 8
_PSF = 0.68  # pixel standard deviation of optical blur + anti-aliasing


def _plane(height: int, width: int) -> tuple[jax.Array, jax.Array]:
    """Return pixel centers in focal-length units, positive to left and up."""
    return (
        (width / 2 - 0.5 - jnp.arange(width))[None, None, :] / (width / 2),
        (height / 2 - 0.5 - jnp.arange(height))[None, :, None] / (width / 2),
    )


def _solid_coverage(normal, u, v, distance, origin_u, origin_v, half, thickness):
    """Four sub-pixel samples of a solid rectangular frame for training.

    A ray lights up if its segment inside the wall slab intersects the outer
    rectangle without lying entirely inside the aperture. Testing both ends
    accounts for the visible side faces. This has no useful pixel gradient.
    """
    y, z = _plane(HEIGHT, WIDTH)
    distance = distance[:, None, None]

    def sample(offset):
        def project(axis):
            return (
                axis[:, 0, None, None]
                + axis[:, 1, None, None] * (y + offset[0] / FOCAL)
                + axis[:, 2, None, None] * (z + offset[1] / FOCAL)
            )

        facing = project(normal)
        inv = 1 / jnp.maximum(facing, 1e-6)
        near = jnp.maximum(distance - thickness, 0.005) * inv
        far = (distance + thickness) * inv

        def interval(axis, origin, radius):
            slope = project(axis)
            origin = origin[:, None, None]
            radius = radius[:, None, None]
            outer = radius + LED_WIDTH
            safe = jnp.where(jnp.abs(slope) < 1e-8, 1e-8, slope)
            a, b = (-outer - origin) / safe, (outer - origin) / safe
            edge = jnp.maximum(jnp.abs(origin + near * slope), jnp.abs(origin + far * slope))
            return jnp.minimum(a, b), jnp.maximum(a, b), edge >= radius

        a, b, horizontal = interval(u, origin_u, half[:, 0])
        c, d, vertical = interval(v, origin_v, half[:, 1])
        inside = jnp.maximum(near, jnp.maximum(a, c)) <= jnp.minimum(far, jnp.minimum(b, d))
        return inside & (facing > 0) & (horizontal | vertical)

    pattern = jnp.array([[-1.0, 3.0], [3.0, 1.0], [-3.0, -1.0], [1.0, -3.0]]) / 8
    return jax.vmap(sample)(pattern).mean(0)


def render(
    pos: jax.Array,
    rotation: jax.Array,
    roll: jax.Array,
    half: jax.Array,
    key: jax.Array | None = None,
    *,
    augment: bool = False,
    solid: int = 0,
    wall_half: float = 0.01,
    pixel_jitter: float = 0.16,
) -> jax.Array:
    """Render [N,36,48,3] linear RGB in [0,1], without a depth image.

    Inputs are camera position relative to the gap [N,3], body-to-world
    rotation [N,3,3], gap roll [N] in radians, clear half sizes [N,2] in m.
    The gap lies in the world YZ plane and its LEDs face the approach (-X).
    Supply one PRNG key to randomize the exposure, channel gains and sensor noise.
    During training the first solid cameras can instead use hard LED edges.
    Pixel jitter is the maximum principal-point shift of augmented soft cameras.
    """
    y, z = _plane(HEIGHT, WIDTH)
    c, s = jnp.cos(roll), jnp.sin(roll)
    distance = -pos[:, 0]
    normal = rotation[:, 0]
    # Each row transforms a camera ray to its gate-frame component.
    u = c[:, None] * rotation[:, 1] + s[:, None] * rotation[:, 2]
    v = -s[:, None] * rotation[:, 1] + c[:, None] * rotation[:, 2]
    origin_u = c * pos[:, 1] + s * pos[:, 2]
    origin_v = -s * pos[:, 1] + c * pos[:, 2]

    def project(line: jax.Array) -> jax.Array:
        return line[:, 0, None, None] + line[:, 1, None, None] * y + line[:, 2, None, None] * z

    facing = project(normal)
    # For ray r=(1,y,z), the projected edges have homogeneous equations
    # [(half +/- origin)*normal +/- distance*axis] dot r = 0.
    # Evaluate the four signed line equations, including pixel footprint,
    # directly in the image plane. No division by a grazing ray's cosine.
    psf = _PSF
    width = LED_WIDTH
    if augment:
        # Approximate the varying anti-aliasing kernel, emitting strip width
        # and sub-pixel calibration error of a second rasterizer.
        key, optics = jax.random.split(key)
        jitter = jax.random.uniform(optics, (4, pos.shape[0], 1, 1), minval=-1.0, maxval=1.0)
        psf = 0.57 + 0.28 * jitter[0]
        width = LED_WIDTH * (1.1 + 0.22 * jitter[1])
        y, z = y + pixel_jitter * jitter[2] / FOCAL, z + pixel_jitter * jitter[3] / FOCAL
        facing = project(normal)
    variance = jnp.square(width * facing) / 12.0 + 1e-10

    def edge(axis: jax.Array, origin: jax.Array, radius: jax.Array, sign: int) -> jax.Array:
        line = (radius + LED_WIDTH / 2 + sign * origin)[:, None] * normal
        line = line + (sign * distance)[:, None] * axis
        blur = jnp.sum(jnp.square(line[:, 1:]), axis=-1)[:, None, None] * (psf / FOCAL) ** 2
        return project(line) * jax.lax.rsqrt(variance + blur)

    du = jnp.minimum(edge(u, origin_u, half[:, 0], 1), edge(u, origin_u, half[:, 0], -1))
    dv = jnp.minimum(edge(v, origin_v, half[:, 1], 1), edge(v, origin_v, half[:, 1], -1))
    outline = jnp.minimum(du, dv)
    glow = jnp.exp(-0.5 * jnp.square(outline))
    glow = jnp.where((distance[:, None, None] > 0) & (facing > 0), glow, 0.0)
    if solid:
        # Straight-through estimator. Vary the optics per episode and keep the
        # smooth camera's local derivative even on a hard visibility change.
        coverage = _solid_coverage(
            normal[:solid],
            u[:solid],
            v[:solid],
            distance[:solid],
            origin_u[:solid],
            origin_v[:solid],
            half[:solid],
            wall_half,
        )
        correction = jax.lax.stop_gradient(coverage - glow[:solid])
        glow = jnp.concatenate((glow[:solid] + correction, glow[solid:]), axis=0)
    color = jnp.asarray(LED_RGB)
    black = 0.012
    if key is not None:
        gains_key, noise_key = jax.random.split(key)
        jitter = jax.random.uniform(gains_key, (pos.shape[0], 1, 1, 4), minval=-1.0, maxval=1.0)
        color = color * (1 + 0.18 * jitter[..., :1] + 0.04 * jitter[..., 1:])
        black = jax.random.uniform(noise_key, (*glow.shape, 1), minval=0.0, maxval=0.024)
    return jnp.clip(black + glow[..., None] * color, 0.0, 1.0)


def features(rgb: jax.Array) -> jax.Array:
    """Extract [N,8] from floating RGB [N,H,W,3] in [0,1], HFOV 90 degrees.

    Order: centroid (left, up) x3, centroid divided by RMS radius, radius x4,
    normalized second moment difference and cross term, confidence. The last
    two moments encode roll modulo pi. Black frames give eight zeros.
    """
    if rgb.ndim != 4 or rgb.shape[-1] != 3:
        raise ValueError("expected RGB frames [N,H,W,3]")
    _, height, width, _ = rgb.shape
    y, z = _plane(height, width)
    weights = jax.nn.relu(0.45 * rgb[..., 1] + 0.55 * rgb[..., 2] - 0.5 * rgb[..., 0] - 0.055)
    mass = weights.sum(axis=(-1, -2))
    inv = 1.0 / jnp.maximum(mass, 1.0)

    def moment(value: jax.Array) -> jax.Array:
        return (weights * value).sum(axis=(-1, -2)) * inv

    cy, cz = moment(y), moment(z)
    yy = moment(y * y) - cy * cy
    zz = moment(z * z) - cz * cz
    yz = moment(y * z) - cy * cz
    # A one-pixel floor avoids unstable normalization of isolated bright pixels.
    trace = jnp.maximum(yy + zz, (2 / width) ** 2)
    radius = jnp.sqrt(trace)
    border = (jnp.abs(y) > 1 - 2 / width) | (jnp.abs(z) > (height - 2) / width)
    confidence = jax.nn.relu(1 - 5 * moment(border))
    present = jnp.minimum(mass * 0.25, 1.0)
    result = jnp.stack(
        [
            3 * cy,
            3 * cz,
            jnp.clip(cy / radius, -4, 4),
            jnp.clip(cz / radius, -4, 4),
            4 * radius,
            (yy - zz) / trace,
            2 * yz / trace,
            confidence,
        ],
        axis=-1,
    )
    return result * present[:, None]
