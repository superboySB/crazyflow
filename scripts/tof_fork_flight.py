"""From a shared pre-action Crazyflow state, simulate eleven candidates and a behavior action."""

import argparse
from multiprocessing.connection import Listener
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np


def branching(advance):
    def branch(data, action, height):
        # Repeat body-relative velocity for five 4 Hz commands, tapering the turn.
        def interval(state, factor):
            command = action.at[2].set(action[2] * factor)
            state, xyz = advance(state, command, height)
            return state, xyz[24::25]

        first, trace = interval(data, 1.0)
        _, rest = jax.lax.scan(interval, first, jnp.array([1.0, 0.8, 0.6, 0.0]))
        return first, jnp.concatenate((trace[None], rest), axis=0)

    def episode(data, actions, height):
        states, paths = jax.vmap(branch, in_axes=(None, 0, None))(data, actions, height)
        # The final slot is the behavior action, unrelated to the expert cost labels.
        return jax.tree.map(lambda x: x[-1], states), paths

    return jax.jit(jax.vmap(episode))


def serve(path):
    from scripts.tof_batch_dynamics import VectorFlight

    batch = VectorFlight("gpu")
    step = branching(batch.flight._advance)
    with Listener(str(path), family="AF_UNIX") as listener:
        print("Ready", flush=True)
        with listener.accept() as conn:
            poses = np.frombuffer(conn.recv_bytes(), dtype="<f4").reshape(-1, 4)
            batch.reset(poses)
            i = 0
            while raw := conn.recv_bytes():
                actions = np.frombuffer(raw, dtype="<f4").reshape(len(poses), 12, 3)
                batch.batch, traces = step(batch.batch, jnp.asarray(actions), batch.height)
                result = np.asarray(traces, dtype="<f4")
                if not np.isfinite(result).all():
                    raise ValueError("Unstable fork")
                conn.send_bytes(result.tobytes())
                if i % 10 == 0:
                    print("step", i, flush=True)
                i += 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", type=Path, required=True)
    serve(parser.parse_args().socket)
