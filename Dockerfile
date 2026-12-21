# Two images from one file:
#   api  FastAPI + the RAG code + the agent (needs torch, FAISS, the embedding model)
#   ui   Streamlit only: it talks to the API over HTTP, so it needs no model at all
#
# Build and run both with:  docker compose up --build
#
# Not in the images, on purpose:
#   - the manuals' text: data/processed and data/index are mounted read-only at runtime
#     (part of it comes from copyrighted AutomationDirect manuals: local use only)
#   - .env and any API key: the LLM settings come from compose's environment
#   - the LLM: Ollama keeps running on the host, with the GPU

FROM python:3.12-slim AS base
COPY --from=ghcr.io/astral-sh/uv:0.13.15 /uv /usr/local/bin/uv
ENV UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH"
WORKDIR /app
RUN useradd --create-home --uid 1000 app


# ------------------------------------------------------------------------------ api
FROM base AS api
# Dependencies first, the code later: changing the code doesn't reinstall torch
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-project
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev

# bge-small (MIT licence) is the embedding model and the tokenizer that counts prompt tokens.
# Downloaded once at build time, so the container starts without internet access. Only what
# sentence-transformers reads (~130 MB): the repo also holds ONNX, OpenVINO and a second copy of
# the weights (~400 MB in all). The files stay root-owned: the app only reads them.
ENV HF_HOME=/app/.hf
RUN python -c "from huggingface_hub import snapshot_download; snapshot_download('BAAI/bge-small-en-v1.5', allow_patterns=['*.json', '*.txt', 'model.safetensors', '1_Pooling/*'])"
ENV HF_HUB_OFFLINE=1

COPY api ./api
USER app
EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]


# ------------------------------------------------------------------------------ ui
FROM base AS ui
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --only-group ui --no-install-project
COPY app ./app
USER app
EXPOSE 8501
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0", \
     "--server.headless=true", "--browser.gatherUsageStats=false"]
