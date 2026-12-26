"""HCSP Phase 2 terminal tests. Ordered near 1/2/A, far 1/2/A.

Adapted from thu-uav/HCSP at 009961b, see docs/HCSP-LICENSE.
"""

import jax.numpy as j


def net(ball_pos):
    x, y, z = j.moveaxis(ball_pos, -1, 0)
    return (j.abs(x) < 0.3) & (j.abs(y) < 3.0) & (z < 2.43)


def winner(drone_pos, wrong_hit_racket, wrong_hit_turn, ball_pos, last_hit_side):
    """Return near win, far win and simultaneous fault. All false if still in play."""
    x, y, z = j.moveaxis(ball_pos, -1, 0)
    ground = z < 0.3
    inside = (j.abs(x) < 6.0) & (j.abs(y) < 3.0) & (x != 0)
    last_fault = (ground & ~inside) | net(ball_pos)
    faults = (drone_pos[..., 2] < 0.3) | wrong_hit_racket | wrong_hit_turn
    near_fault = (
        faults[:, :3].any(-1)
        | (drone_pos[:, :3, 0] < 0.2).any(-1)
        | (ground & inside & (x > 0))
        | (last_fault & ~last_hit_side)
    )
    far_fault = (
        faults[:, 3:].any(-1)
        | (drone_pos[:, 3:, 0] > -0.2).any(-1)
        | (ground & inside & (x < 0))
        | (last_fault & last_hit_side)
    )
    return far_fault & ~near_fault, near_fault & ~far_fault, near_fault & far_fault
