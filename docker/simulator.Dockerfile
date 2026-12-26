# Build from the repository root.
FROM python:3.12-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    SCIPY_ARRAY_API=1 XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=osmesa \
    OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 \
    PYTHONPATH=/nav/src:/nav/refs/up:/nav/refs/ScaleNav/src
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl git libgl1 libegl1 libosmesa6 libglib2.0-0 libgomp1 libglfw3 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /nav/src
COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip python -m pip install pip==26.3.1 \
    && python -m pip install --only-binary=:all: -r requirements.txt \
    && python -m pip check
COPY . .
# No GPU, data or external source checkouts are needed during the build.
RUN JAX_PLATFORMS=cpu python -c "import aer_pear.tasks, aer_pear.telemetry, scale_nav.render"
CMD ["python", "-m", "aer_pear.assets", "--help"]
