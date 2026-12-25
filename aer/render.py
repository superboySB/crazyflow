"""Batched indoor pinhole images for Aer-JEPA, with shared PyTorch and Triton optics.

World axes are +x forward, +y left, +z up. Camera coordinates follow body attitude.
The renderer knows the appearance of each door, but receives no task, target or label.
"""

from collections.abc import Callable
from types import ModuleType

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

HFOV_DEG = 98.0


def _cabinet(op: ModuleType) -> Callable:
    """Intersect an upright box before the closest known surface on each ray."""

    def intersect(box, x, y, z, ix, iy, iz, limit):  # noqa: ANN001, ANN202
        bx, by, hx, hy, bh = box
        ax, ay, az = (bx - x) * ix, (by - y) * iy, (0.5 * bh - z) * iz
        ex, ey, ez = hx * op.abs(ix), hy * op.abs(iy), 0.5 * bh * op.abs(iz)
        near = op.maximum(op.maximum(ax - ex, ay - ey), az - ez)
        far = op.minimum(op.minimum(ax + ex, ay + ey), az + ez)
        hit = (bh > 0) & (near > 0) & (near <= far) & (near < limit)
        t = op.where(hit, near, limit)
        return t, hit, near == (ay - ey), near == (az - ez)

    return intersect


def _shader(op: ModuleType, intersect: Callable) -> Callable:
    """Use one set of intersection and appearance equations on CPU and GPU."""
    slots = range if op is torch else op.static_range

    def shade(u, v, scene, pose):  # noqa: ANN001, ANN202
        front, half, ceiling, left, right, width, height, red_left = scene[:8]
        bx, by, hx, hy, bh, wood, light, paint, offset, tint = scene[8:18]
        x, y, z, roll, pitch, yaw = pose
        # Rz(yaw) Ry(pitch) Rx(roll) @ [1, u, v]
        sr, cr = op.sin(roll), op.cos(roll)
        sp, cp = op.sin(pitch), op.cos(pitch)
        sy, cy = op.sin(yaw), op.cos(yaw)
        uy, uz = cr * u - sr * v, sr * u + cr * v
        ux = cp + sp * uz
        dx, dy, dz = cy * ux - sy * uy, sy * ux + cy * uy, cp * uz - sp
        ix = 1.0 / op.where(op.abs(dx) < 1e-7, 1e-7, dx)
        iy = 1.0 / op.where(op.abs(dy) < 1e-7, 1e-7, dy)
        iz = 1.0 / op.where(op.abs(dz) < 1e-7, 1e-7, dz)
        tx = (op.where(ix > 0, front, -1.0) - x) * ix
        ty = (op.where(iy > 0, half, -half) - y) * iy
        tz = (op.where(iz > 0, ceiling, 0.0) - z) * iz
        room_t = op.minimum(op.minimum(tx, ty), tz)

        # Resolve depth before evaluating a single drawer texture at each pixel.
        t, hit, side, top = intersect(scene[8:13], x, y, z, ix, iy, iz, room_t)
        cab_x, cab_y, cab_hx, cab_hy = bx, by, hx, hy
        for j in slots(18, len(scene), 5):
            box = scene[j : j + 5]
            t, nearer, next_side, next_top = intersect(box, x, y, z, ix, iy, iz, t)
            hit = hit | nearer
            side = op.where(nearer, next_side, side)
            top = op.where(nearer, next_top, top)
            cab_x = op.where(nearer, box[0], cab_x)
            cab_y = op.where(nearer, box[1], cab_y)
            cab_hx = op.where(nearer, box[2], cab_hx)
            cab_hy = op.where(nearer, box[3], cab_hy)
        px, py, pz = x + t * dx, y + t * dy, z + t * dz

        # Painted walls, dado rails and baseboard.
        side_wall = ty == room_t
        wall = op.where(side_wall, 0.86, 1.0) * op.where(pz < 0.89, 0.86, 1.0)
        wall *= op.where((pz < 0.10) | (op.abs(pz - 0.89) < 0.018), 0.53, 1.0)
        wall *= op.where(ceiling - pz < 0.07, 0.78, 1.0)
        plaster = 198.0 + 25.0 * paint
        r = wall * (plaster + 14.0 * tint)
        g = wall * plaster
        b = wall * (plaster - 18.0 * tint + 5.0)
        # Staggered wood flooring and rectangular ceiling panels.
        floor = (room_t == tz) & (iz < 0)
        roof = (room_t == tz) & (iz > 0)
        board = py * 3.0 + offset
        plank = op.floor(board)
        seam = px * 0.63 + plank * 0.41
        joint = ((board - plank) < 0.037) | ((seam - op.floor(seam)) < 0.008)
        grain = op.sin(64.0 * py + 2.0 * op.sin(3.0 * px + plank))
        timber = 139.0 + 45.0 * wood + 8.0 * grain + 10.0 * op.sin(plank * 5.0)
        timber *= op.where(joint, 0.71, 1.0)
        # Contact shadows along the walls and cabinet footprint.
        edge = op.minimum(half - op.abs(py), op.minimum(px + 1.0, front - px))
        clearance = op.maximum(op.abs(px - bx) - hx, op.abs(py - by) - hy)
        timber *= op.where(edge < 0.16, 0.80, 1.0)
        timber *= op.where((bh > 0) & (clearance < 0.29), 0.62 + clearance, 1.0)
        for j in slots(18, len(scene), 5):
            bx2, by2, hx2, hy2, bh2 = scene[j : j + 5]
            clearance2 = op.maximum(op.abs(px - bx2) - hx2, op.abs(py - by2) - hy2)
            timber *= op.where((bh2 > 0) & (clearance2 < 0.29), 0.62 + clearance2, 1.0)
        r = op.where(floor, timber, r)
        g = op.where(floor, timber * (0.75 + 0.12 * tint), g)
        b = op.where(floor, timber * (0.54 + 0.19 * tint), b)
        panel = op.abs(py) < (0.24 + 0.25 * light)
        lamp = panel & (op.cos(3.6 * px + offset) > -0.32)
        roof_luma = op.where(lamp, 283.0, 204.0)
        r = op.where(roof, roof_luma, r)
        g = op.where(roof, roof_luma, g)
        b = op.where(roof, roof_luma + 4.0, b)

        # Two painted doors with casings, inset panels and brushed metal handles.
        is_left = py > 0.5 * (left + right)
        red = is_left == (red_left > 0.5)
        signed = py - op.where(is_left, left, right)
        h = op.abs(signed) / width
        k = pz / height
        face = (room_t == tx) & (ix > 0)
        frame = face & (h < 0.5 + 0.075 / width) & (pz < height + 0.075)
        trim = op.where((h < 0.53) & (k < 1.016), 39.0, 88.0)
        r = op.where(frame, trim, r)
        g = op.where(frame, 0.83 * trim, g)
        b = op.where(frame, 0.74 * trim, b)
        door = face & (h < 0.5) & (k < 1.0)
        panel_edge = op.maximum(h / 0.37, op.abs(op.abs(k - 0.5) - 0.224) / 0.18)
        raised = op.where(panel_edge < 1.0, 0.96, 1.0)
        raised *= op.where(op.abs(panel_edge - 1.0) < 0.059, 0.74, 1.0)
        raised *= 0.87 + 0.13 * k + 0.04 * op.sin(5.0 * signed + paint)
        r = op.where(door, raised * op.where(red, 209.0, 35.0), r)
        g = op.where(door, raised * op.where(red, 55.0, 109.0), g)
        b = op.where(door, raised * op.where(red, 40.0, 208.0), b)
        grip = signed / width * op.where(is_left, -1.0, 1.0)
        knob = door & (op.abs(grip - 0.375) < 0.075) & (op.abs(k - 0.49) < 0.043)
        metal = op.where(op.abs(k - 0.5) < 0.012, 251.0, 76.0)
        r = op.where(knob, metal, r)
        g = op.where(knob, metal, g)
        b = op.where(knob, metal, b)

        # Storage furniture. Texture and drawer layout are independent of the task.
        local = op.where(side, px - cab_x, py - cab_y)
        extent = op.where(side, cab_hx, cab_hy)
        drawer = pz * 3.1
        line = drawer - op.floor(drawer)
        grain = op.sin(91.0 * local + op.sin(5.0 * pz) + 6.0 * offset)
        oak = (99.0 + 55.0 * (1.0 - wood) + 9.0 * grain) * op.where(side, 0.76, 1.0)
        oak *= op.where((line < 0.05) | (op.abs(local) > extent - 0.026), 0.56, 1.0)
        oak = op.where(top, 159.0 + 39.0 * wood, oak)
        pull = (~top) & (op.abs(local) < 0.11) & (op.abs(line - 0.65) < 0.058)
        oak = op.where(pull, 42.0, oak)
        r = op.where(hit, oak, r)
        g = op.where(hit, oak * (0.64 + 0.14 * paint), g)
        b = op.where(hit, oak * (0.42 + 0.12 * paint), b)

        brightness = (0.87 + 0.26 * light) * (1.0 - 0.072 * (u * u + v * v))
        brightness *= 0.96 + 0.045 * op.cos(1.4 * px + 1.1 * py + tint)
        return r * brightness, g * brightness, b * brightness

    return shade


_reference = _shader(torch, _cabinet(torch))
if triton is not None:
    _trace = triton.jit(_shader(tl, triton.jit(_cabinet(tl))))

    @triton.jit
    def _kernel(
        scenes: tl.tensor,
        states: tl.tensor,
        out: tl.tensor,
        H: tl.constexpr,
        W: tl.constexpr,
        B: tl.constexpr,
        FIELDS: tl.constexpr,
    ) -> None:
        n = tl.program_id(0)
        p = tl.program_id(1) * B + tl.arange(0, B)
        s = scenes + n * FIELDS
        a = states + n * 12
        scene = ()
        for i in tl.static_range(FIELDS):
            scene += (tl.load(s + i),)
        pose = (
            tl.load(a),
            tl.load(a + 1),
            tl.load(a + 2),
            tl.load(a + 6),
            tl.load(a + 7),
            tl.load(a + 8),
        )
        inv_f = 2.3007368144 / W
        u = (0.5 * (W - 1) - (p % W)) * inv_f
        v = (0.5 * (H - 1) - (p // W)) * inv_f
        rgb = _trace(u, v, scene, pose)
        for i in tl.static_range(3):
            val = tl.maximum(0.0, tl.minimum(255.0, rgb[i] + 0.5))
            tl.store(out + (n * 3 + i) * H * W + p, val.to(tl.uint8), p < H * W)


@torch.no_grad()
def render(
    scene: torch.Tensor, state: torch.Tensor, height: int = 64, width: int = 96
) -> torch.Tensor:
    """Return uint8 BCHW RGB for the body-mounted pinhole camera with a 98° horizontal FOV."""
    if (
        scene.ndim != 2
        or scene.shape[1] < 18
        or (scene.shape[1] - 18) % 5
        or state.shape != (scene.shape[0], 12)
    ):
        raise ValueError("Expected one scene [B,18+5*k] and one state [B,12] per frame")
    if scene.device != state.device or scene.dtype != torch.float32 or state.dtype != torch.float32:
        raise ValueError("Scene and state must be float32 tensors on the same device")
    if min(height, width) < 1:
        raise ValueError("Empty camera image")
    n = scene.shape[0]
    if triton is not None and scene.is_cuda and n:
        out = scene.new_empty((n, 3, height, width), dtype=torch.uint8)
        with torch.cuda.device(scene.device):
            _kernel[(n, triton.cdiv(height * width, 256))](
                scene.contiguous(), state.contiguous(), out, height, width, 256, scene.shape[1]
            )
        return out
    options = {"device": scene.device, "dtype": scene.dtype}
    inv_f = 2.3007368144 / width
    u = (0.5 * (width - 1) - torch.arange(width, **options)[None, None, :]) * inv_f
    v = (0.5 * (height - 1) - torch.arange(height, **options)[None, :, None]) * inv_f
    fields = scene[:, :, None, None].unbind(1)
    pose = state[:, (0, 1, 2, 6, 7, 8), None, None].unbind(1)
    return (torch.stack(_reference(u, v, fields, pose), 1) + 0.5).clamp_(0, 255).byte()
