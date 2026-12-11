# Self-contained JAX/Crazyflow runtime, using only pinned public PyPI wheels.
ARG BASE_IMAGE=python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64
FROM ${BASE_IMAGE}
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg MUJOCO_GL=egl \
    SCIPY_ARRAY_API=1 XLA_PYTHON_CLIENT_PREALLOCATE=false \
    PIP_DISABLE_PIP_VERSION_CHECK=1
RUN apt-get update \
    && apt-get install --no-install-recommends -y git build-essential libegl1 libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
RUN python -m venv /opt/racing-jax
ENV PATH="/opt/racing-jax/bin:${PATH}"
COPY racing/requirements.txt /tmp/racing-requirements.txt
RUN python -m pip install --no-cache-dir -r /tmp/racing-requirements.txt \
    && python -m pip check \
    && python -m pip freeze > /opt/racing-jax/packages.txt
COPY racing/entrypoint.sh /usr/local/bin/racing-entrypoint
RUN chmod +x /usr/local/bin/racing-entrypoint
WORKDIR /workspace/crazyflow
ENTRYPOINT ["/usr/local/bin/racing-entrypoint"]
CMD ["python", "--version"]
