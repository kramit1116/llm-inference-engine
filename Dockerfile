FROM python:3.12-slim
WORKDIR /app
# CPU-only PyTorch keeps the image small; the model directory is mounted at /model
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir ".[server]"
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/healthz')"
ENTRYPOINT ["python", "-m", "llmengine.server", "--model-dir", "/model", "--host", "0.0.0.0"]
