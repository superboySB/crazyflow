"""A decentralized geometric policy. Each batch row uses one Falcon's 45 local features."""

import json
from pathlib import Path

# Kp, Kd, vertical Kp/Kd, fore/aft and lateral spread, lead, yaw gain,
# horizontal and vertical load feedback, lift correction, tilt gain.
START = (5.0, 3.4, 6.0, 3.8, 0.29, 0.43, 0.65, 0.8, 0.8, 0.9, 0.0, 1.0)


def control(xp, obs, params):
    p = obs[..., :3]
    current = obs[..., 3:12].reshape((*obs.shape[:-1], 3, 3))
    ident = obs[..., 12:15]
    pos = obs[..., 15:18]
    v = obs[..., 27:30]
    error = obs[..., 33:36]
    rot = obs[..., 36:45].reshape((*obs.shape[:-1], 3, 3))
    goal = rot @ current
    yaw = xp.atan2(current[..., 1, 0], current[..., 0, 0])
    yaw_g = xp.atan2(goal[..., 1, 0], goal[..., 0, 0])
    dy = yaw_g - yaw
    delta = xp.atan2(xp.sin(dy), xp.cos(dy))
    kp, kd, hp, hd, front, side, lead, speed, ep, eh, bias, tilt = [
        params[..., i] for i in range(len(START))
    ]
    yaw_i = yaw + xp.minimum(xp.maximum(speed * delta, -lead), lead)
    c, s = xp.cos(yaw_i), xp.sin(yaw_i)
    # Local coordinates of each tether attachment relative to the load odometry sensor.
    x = 1.0 - 2.0 * ident[..., 2]
    y = ident[..., 0] - ident[..., 1]
    anchor = (
        goal[..., 0] * 0.27 * x[..., None]
        + goal[..., 1] * 0.22 * y[..., None]
        + goal[..., 2] * 0.06
    )
    cg, sg = xp.cos(yaw_g), xp.sin(yaw_g)
    ax = (cg * anchor[..., 0] + sg * anchor[..., 1]) + front * x
    ay = (-sg * anchor[..., 0] + cg * anchor[..., 1]) + side * y
    az = 0.06 + tilt * (anchor[..., 2] - 0.06) + xp.sqrt(1.03**2 - front**2 - (side * y) ** 2)
    target = xp.stack((c * ax - s * ay, s * ax + c * ay, az), -1)
    relative = target + p + error - pos
    xy = (
        kp[..., None] * relative[..., :2]
        - kd[..., None] * v[..., :2]
        + ep[..., None] * error[..., :2]
    )
    z = hp * relative[..., 2] - hd * v[..., 2] + eh * error[..., 2] + bias
    zero = 0.0 * z
    return xp.stack(
        (
            xp.clip(xy[..., 0], -5.0, 5.0),
            xp.clip(xy[..., 1], -5.0, 5.0),
            xp.clip(z, -4.0, 5.0),
            zero,
            zero,
        ),
        -1,
    )


class Feedback:
    def __init__(self, path, device):
        import torch

        model = {"parameters": START} if path == "geometric" else json.loads(Path(path).read_text())
        params = model["parameters"]
        self.gain = float(model.get("integral_gain", 0.0))
        self.memory = None
        self.age = None
        self.params = torch.as_tensor(params, device=device, dtype=torch.float32)

    def act(self, obs):
        import torch

        # The last frame is current. The first post-reset load orientation may still be cached.
        batch = torch.stack([item[:, -45:] for item in obs.values()], 1)
        actions = control(torch, batch, self.params)
        if self.gain:
            if self.memory is None:
                self.memory = torch.zeros_like(actions[..., :3])
                self.age = torch.zeros_like(actions[..., :1])
            self.memory, actions = trim(
                torch, self.memory, self.age, batch[..., 33:36], actions, self.gain
            )
            self.age += 1
        return {uid: actions[:, i] for i, uid in enumerate(obs)}

    def reset_ended(self, terminated, timeout):
        if self.memory is None:
            return
        reset = (terminated | timeout).reshape(-1, 1, 1)
        self.memory.masked_fill_(reset, 0.0)
        self.age.masked_fill_(reset, 0.0)


def trim(xp, memory, age, error, command, gain):
    """Integrate local load error after takeoff. Input rate is fixed at 100 Hz."""
    correction = xp.clip(memory + 0.01 * gain * xp.where(age >= 200, error, 0.0), -1.25, 1.25)
    a = command[..., :3] + correction
    return correction, xp.stack(
        (
            xp.clip(a[..., 0], -5.0, 5.0),
            xp.clip(a[..., 1], -5.0, 5.0),
            xp.clip(a[..., 2], -4.0, 5.0),
            command[..., 3],
            command[..., 4],
        ),
        -1,
    )
