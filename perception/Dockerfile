FROM ghcr.io/astral-sh/uv:0.11.6 AS uv
FROM python:3.12.12-slim
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_PROJECT_ENVIRONMENT=/opt/venv PATH=/opt/venv/bin:$PATH
WORKDIR /workspace
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project && useradd -m -u 10001 trainer
COPY perception ./perception
COPY configs ./configs
USER trainer
CMD ["python","-m","perception.cli","doctor"]
