FROM python:3.12-slim
RUN apt-get -qq update && apt-get install -qy --no-install-recommends \
    chromium-headless-shell fonts-liberation fonts-noto-cjk && apt-get clean
RUN python -m pip install --no-cache-dir numpy==2.2.6 "Pillow>=11,<13" playwright==1.57.0
ENV HOME=/tmp PYTHONDONTWRITEBYTECODE=1
USER 10001:10001
WORKDIR /tmp
