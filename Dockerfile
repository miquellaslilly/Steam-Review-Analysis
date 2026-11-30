FROM python:3.15.2-slim
COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /usr/local/bin/uv

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src/ src/
RUN uv sync --locked --no-dev --no-editable --no-cache
COPY config/config.yaml config/config.yaml

ENTRYPOINT ["/app/.venv/bin/steam-absa"]
CMD ["stages"]
