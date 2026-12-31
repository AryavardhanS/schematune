FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY schematune/ schematune/
RUN pip install --no-cache-dir torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir ".[train,web]"
RUN useradd -m -u 10001 app
COPY --chown=app:app artifacts/ /app/artifacts/
USER app
ENV HF_HOME=/home/app/.cache/huggingface SCHEMATUNE_ENGINE=structured SCHEMATUNE_STRUCTURED_WEIGHTS=/app/artifacts/structured/best.safetensors
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3).read()"
CMD ["uvicorn","schematune.api:app","--host","0.0.0.0","--port","8000"]
