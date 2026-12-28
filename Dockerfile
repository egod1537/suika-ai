FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential cmake ninja-build \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY . .

RUN python -m pip install --no-cache-dir \
        scikit-build-core==0.11.6 pybind11==3.0.1 numpy==2.2.6 \
    && python -m pip install --no-cache-dir --no-build-isolation .

EXPOSE 8778
CMD ["python", "-m", "merge_sim.web", "--host", "0.0.0.0", "--config", "/app/configs/web-desktop.json", "--port", "8778"]
