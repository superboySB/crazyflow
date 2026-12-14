FROM ubuntu:24.04
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ca-certificates git g++ libeigen3-dev=3.4.0-4 python3-numpy=1:1.26.4+ds-6ubuntu1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /teacher
COPY gcopter/include ./include
COPY LICENSE gcopter.cpp ./
RUN g++ -std=c++17 -O3 -DNDEBUG -fPIC -shared -I /usr/include/eigen3 -I include gcopter.cpp -o gcopter.so
COPY synthesize.py verify_flights.py ./
