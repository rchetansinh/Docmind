FROM python:3.13-slim AS base
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HOME=/app/.cache/hf
WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install .

# run as non-root
RUN useradd -m app && mkdir -p /app/data /app/.cache && chown -R app /app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "docmind.api:app_factory", "--factory", "--host", "0.0.0.0", "--port", "8000"]
