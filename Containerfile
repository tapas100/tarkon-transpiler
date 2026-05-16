# Build with: podman build -t tarkon-transpiler .
# Run with:   podman run --env-file .env -p 7000:7000 tarkon-transpiler
# Compose:    podman-compose -f podman-compose.yml up

FROM docker.io/python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src/ ./src/
EXPOSE 7000
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "7000"]
