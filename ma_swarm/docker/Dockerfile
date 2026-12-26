FROM python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    SCIPY_ARRAY_API=1 XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=osmesa \
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/matplotlib HOME=/tmp
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libegl1 libosmesa6 libglib2.0-0 libgomp1 libglfw3 fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /work
COPY requirements-cpu.lock requirements-gpu.lock ./
ARG BACKEND=gpu
RUN --mount=type=cache,target=/root/.cache/pip \
    PIP_CACHE_DIR=/root/.cache/pip python -m pip install --requirement "requirements-${BACKEND}.lock" \
    && python -m pip check
RUN JAX_PLATFORMS=cpu python -c "import jax, mujoco, tensorboard, optax; print(jax.devices())"
