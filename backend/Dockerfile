# Job Copilot backend. Build from the backend folder:  docker build -t job-copilot-api .
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY app ./app
COPY data/sample_resume.md data/sample_resume.md
COPY data/jobs data/jobs

# Keyword search by default: fits a small (512 MB) instance and starts instantly.
# Set COPILOT_EMBEDDINGS=fastembed on a bigger instance for local embeddings.
ENV COPILOT_EMBEDDINGS=bm25 PORT=8000
RUN useradd --create-home app && mkdir -p /app/data /var/data && chown -R app /app/data /var/data
USER app
EXPOSE 8000
CMD ["sh", "-c", "uv run --no-sync uvicorn app.main:app --host 0.0.0.0 --port ${PORT} --proxy-headers --forwarded-allow-ips='*'"]
