FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml setup.py README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir ".[gateway,pdf,semantic]"

# Needs SOFTMAXX_UPSTREAM: the address of a model server, or "mock" to try it without one.
EXPOSE 8080
CMD ["softmaxx-gateway", "--host", "0.0.0.0", "--port", "8080"]
