"""Batched 3DGS four-view sensor equivalent to scale_nav.tof.ToFSensor on GPU."""

from pathlib import Path

import numpy as np
import torch
import triton
import triton.language as tl

from scale_nav.tof import BODY_RAYS, ToFSensor


@triton.jit
def _cast(occupied, columns, meta, scene, origin, direction, out, R: tl.constexpr):
    b = tl.program_id(0)
    ray = tl.program_id(1) * R + tl.arange(0, R)
    step = tl.arange(0, 256)
    room = tl.load(scene + b)
    m = meta + room * 5
    nx = tl.load(m).to(tl.int32)
    ny = tl.load(m + 1).to(tl.int32)
    nz = tl.load(m + 2).to(tl.int32)
    oc = tl.load(m + 3)
    oo = tl.load(m + 4)
    tx = tl.load(origin + 3 * b)
    ty = tl.load(origin + 3 * b + 1)
    tz = tl.load(origin + 3 * b + 2)
    slot = b * 256 + ray
    dx = tl.load(direction + slot * 3)
    dy = tl.load(direction + slot * 3 + 1)
    dz = tl.load(direction + slot * 3 + 2)
    t = (step + 1) * 0.5
    x = (tx + dx[:, None] * t[None, :]).to(tl.int32)
    y = (ty + dy[:, None] * t[None, :]).to(tl.int32)
    z = (tz + dz[:, None] * t[None, :]).to(tl.int32)
    inside = (x >= 0) & (x < nx) & (z >= 0) & (z < nz) & (y >= 0) & (y < ny) & (step[None, :] < 199)
    col = tl.load(columns + oc + x * nz + z, mask=inside, other=0)
    hit = tl.load(occupied + oo + col * ny + y, mask=inside & (col > 0), other=0)
    first = tl.min(tl.where(hit != 0, step[None, :] + 1, 200), axis=1)
    tl.store(out + slot, first.to(tl.uint8))


class Rooms:
    def __init__(self, root, names, device="cuda"):
        self.names = names
        self.root = Path(root)
        self.device = device
        self.rays = torch.as_tensor(BODY_RAYS.copy(), device=device).reshape(-1, 3)
        arrays = [[] for _ in range(9)]
        offset = [0, 0, 0]
        for name in names:
            with np.load(self.root / f"{name}.npz") as d:
                c, o, f = d["columns"], d["occupied"], d["field"]
                poses = d["poses"]
                mark = torch.as_tensor
                parts = (
                    c.flatten(),
                    o.flatten().view(np.uint8),
                    f.flatten(),
                    np.array([*c.shape[:1], o.shape[1], c.shape[1], *offset[:2]], np.int64),
                    np.array([*f.shape, offset[2]], np.int64),
                    d["origin"],
                    d["offset"],
                    poses,
                    d["endpoints"],
                )
                for group, value in zip(arrays, parts, strict=True):
                    group.append(mark(value, device=device))
                offset = [off + v.size for off, v in zip(offset, (c, o, f), strict=True)]
        self.ids = torch.cat(
            [
                torch.full((len(ps),), i, dtype=torch.long, device=device)
                for i, ps in enumerate(arrays[-2])
            ]
        )
        self.goal_ids = torch.cat(
            [
                torch.full((len(ps),), i, dtype=torch.long, device=device)
                for i, ps in enumerate(arrays[-1])
            ]
        )
        (
            self.occupied_columns,
            self.occupied,
            self.field,
            self.meta,
            self.size,
            self.origin,
            self.offset,
            self.poses,
            self.endpoints,
        ) = [(torch.stack(g) if 3 <= i <= 6 else torch.cat(g)) for i, g in enumerate(arrays)]
        self.spacing = 0.025

    def ranges(self, scenes, poses):
        b = len(scenes)
        x, y, z, yaw = poses.unbind(1)
        c, s = yaw[:, None].cos(), yaw[:, None].sin()
        f, l, u = self.rays.unbind(1)
        direction = torch.stack((c * f - s * l, u.expand(b, -1), -s * f - c * l), -1).contiguous()
        origin = (torch.stack([x, z, -y], 1) / 0.04 - self.origin[scenes]).contiguous()
        output = torch.empty((b, 4, 8, 8), device=poses.device, dtype=torch.uint8)
        _cast[(b, 16)](
            self.occupied,
            self.occupied_columns,
            self.meta,
            scenes.contiguous(),
            origin,
            direction,
            output,
            16,
            enable_fp_fusion=False,
        )
        return output

    def sdf(self, scenes, xz):
        """Nearest grid clearance. The caller supplies one scene per batch item."""
        d = xz.reshape(len(scenes), -1, 2)
        i = ((d - self.offset[scenes, None]) / self.spacing).round().long()
        x, z = i.unbind(-1)
        nx, nz, start = self.size[scenes, None].unbind(-1)
        valid = (x >= 0) & (x < nx) & (z >= 0) & (z < nz)
        index = torch.where(valid, x * nz + z + start, 0)
        return torch.where(valid, self.field[index], -1.0).reshape(xz.shape[:-1])

    def parity(self):
        dev = self.device
        indices = torch.arange(0, len(self.poses), 7, device=dev)
        rooms = self.ids[indices]
        poses = self.poses[indices]
        pred = self.ranges(rooms, poses).cpu().numpy()
        errors = []
        for sid, name in enumerate(self.names):
            branch = (rooms == sid).cpu().numpy()
            if not np.any(branch):
                continue
            with np.load(self.root / f"{name}.npz") as d:
                sensor = ToFSensor.__new__(ToFSensor)
                sensor._origin, sensor._columns, sensor._occupied = (
                    d["origin"],
                    d["columns"],
                    d["occupied"],
                )
                truth = np.stack([sensor.sense(p) for p in poses[branch].cpu().numpy()])
            errors.append(np.abs(truth - pred[branch] * 0.02))
        err = np.concatenate(errors)
        return {
            "positions": len(poses),
            "rays": err.size,
            "different": int((err > 1e-5).sum()),
            "mae_m": float(err.mean()),
        }
