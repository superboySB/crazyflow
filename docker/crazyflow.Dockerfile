FROM python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    SCIPY_ARRAY_API=1 \
    XLA_PYTHON_CLIENT_PREALLOCATE=false \
    MPLBACKEND=Agg \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

COPY requirements-cpu.lock requirements-gpu.lock /opt/rgb-yopo/
ARG DEVICE=cpu
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install --only-binary=:all: --no-deps -r "/opt/rgb-yopo/requirements-${DEVICE}.lock" \
    && python -m pip check
WORKDIR /work
CMD ["python", "-m", "rgb_yopo.train", "--help"]
