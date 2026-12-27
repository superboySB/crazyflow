FROM python:3.11-slim-bookworm@sha256:239247b4474bd06f64928957080b8b3f0e6b889288c1d1c9cbe77ad489628254
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential ca-certificates libgl1 libgl1-mesa-dri libglu1-mesa libegl1 libosmesa6 \
    libglib2.0-0 libgomp1 libopengl0 libsm6 libxrender1 libxext6 libxcb-xinerama0 \
    libxkbcommon-x11-0 libfontconfig1 libdbus-1-3 fonts-dejavu-core xvfb xauth \
    && rm -rf /var/lib/apt/lists/*
COPY scripts/fetch.py /opt/fetch.py
RUN python /opt/fetch.py
ARG TORCH_INDEX=https://download.pytorch.org/whl/cu128
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip download --no-deps --dest /tmp/wheels --index-url "${TORCH_INDEX}" torch==2.7.0 \
    && python -m pip install /tmp/wheels/torch-*.whl && rm -rf /tmp/wheels
COPY requirements.txt /opt/requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install -r /opt/requirements.txt && python -m pip check \
    && cd /deps/Genesis && python setup.py build_ext --inplace && rm -rf build
ENV PYTHONPATH=/work:/deps/Genesis:/deps/rsl:/deps/Flare \
    HOME=/tmp XDG_CACHE_HOME=/cache OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    MPLBACKEND=Agg JAX_PLATFORMS=cpu
WORKDIR /work
RUN python -c "import torch, genesis, rsl_rl, jax, tensorboard; print(torch.__version__,jax.devices())"
