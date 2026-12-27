FROM python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=disabled OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg MPLCONFIGDIR=/tmp/matplotlib HOME=/tmp \
    PYTHONPATH=/work:/work/upstream
ARG BACKEND=cpu
WORKDIR /work
COPY requirements*.lock ./
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install -r requirements-${BACKEND}.lock && python -m pip check \
    && ln -s "$(python -c 'import imageio_ffmpeg;print(imageio_ffmpeg.get_ffmpeg_exe())')" /usr/local/bin/ffmpeg
