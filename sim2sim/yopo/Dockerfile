FROM python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64
ENV PATH=/usr/local/cuda-12.8/bin:$PATH \
    PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    PYTHONPATH=/sim/upstream/YOPO
WORKDIR /sim
ARG DEBIAN_MIRROR=https://deb.debian.org
# PCL headers and its I/O runtime suffice. Avoid pulling unrelated desktop tools.
RUN sed -i "s|http://deb.debian.org|${DEBIAN_MIRROR}|g" /etc/apt/sources.list.d/debian.sources \
    && apt-get -o Acquire::Retries=5 update \
    && apt-get -o Acquire::Retries=5 install -y --no-install-recommends \
       curl g++ libboost-dev libeigen3-dev libpcl-io1.13 libyaml-cpp-dev libopencv-core-dev \
       libgl1 libglib2.0-0 xvfb xauth \
    && apt-get download libpcl-dev && dpkg-deb -x libpcl-dev*.deb / \
    && rm -rf *.deb /var/lib/apt/lists/*
COPY cuda.sha256 ./
ARG CUDA_REPO=https://developer.download.nvidia.com/compute/cuda/repos/debian12/x86_64
RUN while read -r sha file; do \
      curl -fsSL --retry 5 "$CUDA_REPO/$file" -o "$file" || exit 1; \
    done < cuda.sha256 && sha256sum -c cuda.sha256 \
    && for file in *.deb; do dpkg-deb -x "$file" / || exit 1; done && rm *.deb
ARG PYPI=https://pypi.org/simple
RUN python -m pip install --index-url "$PYPI" --no-cache-dir \
       numpy==2.2.6 scipy==1.15.3 opencv-python==4.11.0.86 ruamel.yaml==0.18.14 pybind11==2.13.6 \
       'torch @ https://download.pytorch.org/whl/cpu/torch-2.7.0%2Bcpu-cp312-cp312-manylinux_2_28_x86_64.whl#sha256=64123c05615e27368c7a7816f6e39c6d219998693beabde0b0b9cedf91b5ed8b'
COPY upstream ./upstream
COPY upstream.sha256 adapt.py envelope.cu bridge.cpp build.sh ./
RUN sha256sum -c upstream.sha256 && bash build.sh
COPY evaluate.py smoke.py ./
WORKDIR /work
ENTRYPOINT ["python", "/sim/evaluate.py"]
