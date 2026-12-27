FROM python:3.11-slim-bookworm@sha256:239247b4474bd06f64928957080b8b3f0e6b889288c1d1c9cbe77ad489628254
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential git cmake ninja-build pkg-config file libxml2-utils \
    libssl-dev libeigen3-dev libncurses-dev ca-certificates \
    && rm -rf /var/lib/apt/lists/*
RUN --mount=type=cache,target=/root/.cache/pip python -m pip install \
    empy==3.3.4 jinja2==3.1.6 kconfiglib==14.1.0 jsonschema==4.23.0 \
    lxml==5.4.0 packaging==24.2 pyros-genmsg==0.5.8 pyyaml==6.0.2 \
    numpy==1.26.4 setuptools==80.9.0 toml==0.10.2 future==1.0.0 \
    pyserial==3.5 six==1.17.0 sympy==1.14.0 cerberus==1.3.7
WORKDIR /build
