# One image, three roles: `serve` (the platform API), `simulate` (the OPC UA fleet) and `gateway` (OPC UA to MQTT).
# Data and the exported model bundle are mounted at /data, never baked in.

FROM python:3.13-slim-trixie AS build
# ecos (via scikit-survival) has no Linux wheel for Python 3.13 and compiles from source; the compiler stays here.
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.13.3 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
# Dependencies first, in their own layer, so a code change does not reinstall them.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --locked --no-dev --no-install-project
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-dev --no-editable

FROM python:3.13-slim-trixie
# LightGBM needs the OpenMP runtime.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 predmaint
COPY --from=build /app/.venv /app/.venv
ENV PATH=/app/.venv/bin:$PATH PREDMAINT_DATA_DIR=/data PYTHONUNBUFFERED=1
WORKDIR /app
USER predmaint
EXPOSE 8010 4840
ENTRYPOINT ["predmaint"]
CMD ["serve", "--host", "0.0.0.0"]
