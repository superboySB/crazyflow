"""Apply known impulses to upstream UAM models. Compare the force computed from momentum."""

import json
from pathlib import Path

import mujoco as mj
import numpy as np


def main():
    rows = []
    for name in ("cabinet", "peginhole_difficult_1", "rotatevalve"):
        xml = Path("outputs/upstream/am_mujoco_ws/envs/assets") / (
            "hexa_scorpion_4dofarm_" + name + ".xml"
        )
        m = mj.MjModel.from_xml_path(str(xml))
        body = m.body("base_link").id
        mass = m.body_subtreemass[body]
        assert np.allclose(m.opt.gravity, 0) and m.opt.timestep == 0.02
        errors = []
        for force in np.random.default_rng(437).uniform(-10, 10, (256, 3)):
            d = mj.MjData(m)
            mj.mj_forward(m, d)
            mj.mj_subtreeVel(m, d)
            p0 = d.subtree_linvel[body].copy() * mass
            d.ctrl[:3] = force
            mj.mj_step(m, d)
            mj.mj_forward(m, d)
            mj.mj_subtreeVel(m, d)
            residual = (d.subtree_linvel[body] * mass - p0) / m.opt.timestep - force
            errors.append(np.linalg.norm(residual))
        rows.append(
            dict(
                task=name,
                samples=len(errors),
                simulator=mj.__version__,
                kg=float(mass),
                max_n=float(max(errors)),
                mean_n=float(np.mean(errors)),
            )
        )
    print(rows)
    Path("outputs/impulse.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
