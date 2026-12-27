FROM python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=osmesa \
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/matplotlib HOME=/tmp
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libegl1 libosmesa6 libglib2.0-0 libgomp1 libglfw3 fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /work
COPY lock/*.lock /lock/
ARG PIP_INDEX_URL=https://pypi.org/simple
RUN --mount=type=cache,target=/root/.cache/pip \
    PIP_CACHE_DIR=/root/.cache/pip python -m pip install --no-deps -r /lock/core.lock -r /lock/tf.lock
ARG DEVICE=cpu
RUN --mount=type=cache,target=/root/.cache/pip \
    if [ "$DEVICE" = gpu ]; then PIP_CACHE_DIR=/root/.cache/pip python -m pip install --no-deps -r /lock/plugin.lock -r /lock/cuda.lock; fi
RUN JAX_PLATFORMS=cpu python -c 'import tensorflow, jax, brax, mujoco, tensorboard, optax; print(jax.devices())'
ENV PYTHONPATH=/work OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=2

# Include CUDA runtime libraries from the image itself for the pinned JAX plugin.
COPY gpu-entrypoint /usr/local/bin/gpu-entrypoint
ENTRYPOINT ["/usr/local/bin/gpu-entrypoint"]
