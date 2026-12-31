# syntax=docker/dockerfile:1
FROM python:3.12-slim AS engine

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    CMAKE_BUILD_PARALLEL_LEVEL=2

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential cmake ninja-build \
    && rm -rf /var/lib/apt/lists/*

RUN python -m pip install --no-cache-dir \
        scikit-build-core==0.11.6 pybind11==3.0.1

WORKDIR /src
COPY CMakeLists.txt pyproject.toml README.md ./
COPY cmake/ cmake/
COPY configs/ configs/
COPY include/ include/
COPY bindings/ bindings/
COPY src/ src/
COPY python/merge_sim/__init__.py python/merge_sim/
RUN --mount=type=cache,target=/tmp/build,sharing=locked \
    python -m pip install --prefix=/opt/game --no-cache-dir --no-build-isolation \
      --config-settings=build-dir=/tmp/build --no-deps .

FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OPENBLAS_NUM_THREADS=1
RUN python -m pip install --no-cache-dir numpy==2.2.6
COPY --from=engine /opt/game/ /usr/local/
COPY python/merge_sim/ /usr/local/lib/python3.12/site-packages/merge_sim/
WORKDIR /app
COPY configs/ configs/

EXPOSE 8778
USER 10001:10001
CMD ["merge-sim-classic", "--host", "0.0.0.0", "--port", "8778"]
