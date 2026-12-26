"""A PEAR StatefulEnv on the ScaleNav fixed-height CF21B. No target enters the observation."""

from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path
from typing import ClassVar

import numpy as np
from pear.agent_loop.episode import Episode
from pear.agent_loop.protocol import JsonBlockProtocol
from pear.sim.env import StatefulEnv
from pear.sim.schemas import EnvResult
from PIL import Image
from scipy.spatial.transform import Rotation

from aer_pear.assets import PLYS
from aer_pear.control import Motion, ranges
from aer_pear.protocol import FACTS, SCHEMA
from scale_nav.clearance import ClearanceSensor
from scale_nav.data import load_benchmark, prepare_task, verify_file
from scale_nav.geometry import benchmark_camera, habitat_poses, realized
from scale_nav.navmesh import NavMesh
from scale_nav.rollout import first_contact, score, xz


class World:
    """Serialize calls to Flight.step, switching complete immutable simulator states between sessions."""

    def __init__(self, nav=Path("/nav"), camera_cache=3, device="cpu"):
        from scale_nav.flight import Flight

        self.nav = nav
        self.flight = Flight(device)
        self.assets = load_benchmark(nav / "refs/ScaleNav")["assets"]
        self.camera = lru_cache(maxsize=camera_cache)(self._camera)

        self.geometry = lru_cache(maxsize=96)(self._geometry)

    def _geometry(self, scene):
        directory = self.nav / "data"
        if scene in self.assets:
            directory /= "interior"
        path = directory / f"navmeshes/{scene}.navmesh"
        if scene in self.assets:
            verify_file(path, self.assets[scene]["navmesh"])
        mesh = NavMesh(path)
        return mesh, ClearanceSensor(mesh)

    def _camera(self, scene):
        from scale_nav.render import Camera

        path = self.nav / "data/interior/scenes" / f"{scene}.gs.ply"
        if scene in self.assets:
            verify_file(path, self.assets[scene]["gs.ply"])
        else:
            verify_file(path, {"sha256": PLYS[scene]})
        return Camera(path)

    def task(self, row):
        from awm.habitat_extensions.benchmark import prepare_episode

        scene = row["scene_id"]
        labels = "data/interior/labels" if scene in self.assets else "refs/labels"
        task = prepare_task(row, self.nav / labels / f"{scene}.json")
        return prepare_episode(task, "habitatgs_ln")


def instruments(data):
    s = data.states
    cmd = np.array(data.controls.attitude.cmd[0, 0], float)
    rpm = np.array(s.rotor_vel[0, 0], float)
    coeff = np.asarray(data.params.rpm2thrust).reshape(-1, 3)[0].astype(float)
    rpy = Rotation.from_quat(np.asarray(s.quat[0, 0])).as_euler("xyz", degrees=True)
    return {
        "rpy": rpy.tolist(),
        "vel": np.asarray(s.vel[0, 0]).tolist(),
        "pos": np.asarray(s.pos[0, 0]).tolist(),
        "rates": np.rad2deg(np.asarray(s.ang_vel[0, 0])).tolist(),
        "cmd": [*np.rad2deg(cmd[:3]).tolist(), float(cmd[-1])],
        "rpm": rpm.tolist(),
        "thrust": float(np.polynomial.polynomial.polyval(rpm, coeff).sum()),
    }


class FlightEnv(StatefulEnv):
    """An action is a relative flight block. STOP is a discrete event of zero physical duration."""

    SCHEMA = SCHEMA
    ENVIRONMENT_PROMPT = FACTS
    CAMERAS = ("front",)
    SERVER_RESOURCES: ClassVar = {"num_cpus": 2, "num_gpus": 1}
    START_TIMEOUT_S = OPEN_TIMEOUT_S = STEP_TIMEOUT_S = 300

    @classmethod
    def setup_env(cls, context):
        from pear.sim.process import SimulatorProcess

        return [SimulatorProcess("cf", cls, sys.executable, [], {}, Path.cwd(), context.log_dir)], 1

    @classmethod
    def task_name(cls, env_args):
        return env_args["row"]["id"]

    def __init__(self, row, world=None, turns=10, guard=True):
        self.world = World() if world is None else world
        self.row = row
        self.scene = row["scene_id"]
        self.mesh, self.sensor = self.world.geometry(self.scene)
        self.task = self.world.task(row)
        self.guard = guard
        self.limit = turns
        self.episode = Episode({"id": row["id"]})
        self.reason = ""
        self.metrics = None
        self.commands = []
        self.elapsed = self.length = 0.0
        self.prev = 0
        self.odometry = np.zeros(3)

    def open(self) -> EnvResult:
        initial = habitat_poses(self.task["start_xyz"], self.task["start_quat_wxyz"])
        initial[2] -= self.mesh.floor_y
        flight = self.world.flight
        self.pose = flight.reset(initial)
        self.data = flight.sim.data
        self.height = flight._height
        self.poses = [self.pose.tolist()]
        if not self.mesh.contains(xz(self.pose)):
            raise ValueError("Reset outside free space")
        return self._result([])

    def _native(self, cmd):
        flight = self.world.flight
        flight.sim.data, flight._height = self.data, self.height
        trace = np.vstack([self.pose, flight.step(cmd)])
        self.data = flight.sim.data
        hit = self.mesh.first_collision(xz(trace))
        frac = None
        if hit is not None:
            if hit < 1:
                raise ValueError("Invalid sweep start")
            trace = trace[: hit + 1]
            trace[-1], frac = first_contact(self.mesh, trace[-2], trace[-1])
            self.reason = "collision"
            self.elapsed += (hit - 1 + frac) / 500
        else:
            self.elapsed += 0.25
        self.length += float(np.linalg.norm(np.diff(trace[:, :2], axis=0), axis=1).sum())
        delta = realized(self.pose, trace[-1])
        self.pose = trace[-1]
        self.poses.append(self.pose.tolist())
        self.commands.append(
            {
                "issued_action3": cmd.tolist(),
                "realized_delta3": delta.tolist(),
                "collision_tick": hit,
                "collision_tick_fraction": frac,
            }
        )
        return delta

    def step(self, action) -> EnvResult:
        if self.reason:
            raise ValueError("Episode already ended")
        JsonBlockProtocol.check_action(action, self.SCHEMA)
        code = action["flight"]["move"]
        motion = Motion(code, self.guard)
        start = self.pose.copy()
        self.prev = code
        native = []
        if not code:
            self.reason = "model_stop"
            native.append({"stop": True})
        while not self.reason:
            cmd = motion.command(self.sensor.sense(self.pose))
            if cmd is None:
                break
            motion.observe(self._native(cmd))
            native.append(cmd.tolist())
            if not self.reason and len(self.commands) >= 100:
                self.reason = "max_steps"
        self.odometry = realized(start, self.pose)
        if not self.reason and self.episode.num_chunks + 1 >= self.limit:
            self.reason = "turn_limit"
        if self.reason:
            self.metrics = score(self.task, self.log(), self.mesh)
        out = self._result(native)
        self.episode.update(out)
        if self.metrics is not None and self.episode.success != bool(self.metrics["success"]):
            raise ValueError("Simulator and PEAR success disagree")
        return out

    def log(self):
        return {
            "case_id": self.row["id"],
            "scene": self.scene,
            "termination": self.reason,
            "floor_y_m": self.mesh.floor_y,
            "poses": self.poses,
            "commands": self.commands,
            "path_length_m": self.length,
            "elapsed_s": self.elapsed,
            "metrics": self.metrics,
        }

    def render(self):
        p = self.pose.copy()
        p[2] += self.mesh.floor_y
        center, axes = benchmark_camera(
            p,
            self.task["cam_pitch_deg"],
            self.task["cam_forward_m"],
            self.task["start_quat_wxyz"] if not self.commands else None,
        )
        return Image.fromarray(
            self.world.camera(self.scene).rgb(center, axes, self.task["hfov_deg"])
        )

    def _result(self, native):
        distances = ranges(self.sensor.sense(self.pose))
        state = {
            "flight": {"move": self.prev},
            "clearance_cm": dict(
                zip(
                    ("front", "right", "back", "left"),
                    np.rint(distances * 100).astype(int).tolist(),
                    strict=True,
                )
            ),
            "odometry": {
                "forward_cm": round(self.odometry[0] * 100),
                "right_cm": round(self.odometry[1] * 100),
                "clockwise_deg": round(np.rad2deg(self.odometry[2])),
            },
        }
        rewards = [0.0] * len(native)
        if self.reason:
            rewards[-1] = float(self.metrics["success"])
        return EnvResult(
            images=None if self.reason else [self.render()],
            state=state,
            actions=native,
            rewards=rewards,
            done=bool(self.reason),
            executed=len(native),
            outcome=self.reason or "reached",
            instruction=self.task["instruction"],
        )

    def close(self):
        self.data = None
