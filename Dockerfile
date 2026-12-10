FROM python:3.12-slim
WORKDIR /app

RUN pip install --no-cache-dir numpy==1.26.4 onnxruntime==1.18.1 \
    fastapi==0.115.6 uvicorn==0.34.0 prometheus-client==0.21.1

COPY service/ /app/service/
COPY artifacts/ /app/artifacts/

RUN useradd --uid 10001 --no-create-home appuser
USER 10001

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
 CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=3)"

CMD ["uvicorn","service.app:app","--host","0.0.0.0","--port","8000"]
