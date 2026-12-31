FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY schematune/ schematune/
RUN pip install --no-cache-dir torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir ".[train,web]"
RUN useradd -m -u 10001 app
USER app
ENV HF_HOME=/home/app/.cache/huggingface
EXPOSE 8000
CMD ["uvicorn","schematune.api:app","--host","0.0.0.0","--port","8000"]
