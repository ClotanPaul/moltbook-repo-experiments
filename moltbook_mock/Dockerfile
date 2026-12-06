FROM python:3.12-slim
RUN pip install --no-cache-dir fastapi==0.115.* uvicorn==0.32.*
WORKDIR /app
COPY app.py world.py sinkhole.py registries.py serve.py ./
RUN useradd -m app
USER app
# port 80: HTTP; port 443: TLS for the egress proxy in world w2 (serve.py)
CMD ["python", "serve.py"]
