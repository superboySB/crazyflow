FROM python:3.12-slim-bookworm
ENV SCIPY_ARRAY_API=1 XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=osmesa \
    PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 \
    PYTHONPATH=/nav/src:/nav/refs/ScaleNav/src HOME=/nav/cache TMPDIR=/nav/tmp
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl git fonts-noto-cjk libgl1 libegl1 libosmesa6 libglib2.0-0 libgomp1 libglfw3 \
    && rm -rf /var/lib/apt/lists/* && mkdir -p /nav/tmp /nav/cache
WORKDIR /nav/src
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt huggingface-hub==0.29.3 && python -m pip check
COPY . .
CMD ["python", "-m", "scale_nav.evaluate", "--help"]
