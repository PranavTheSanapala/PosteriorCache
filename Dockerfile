FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml setup.py README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir ".[gateway,pdf,semantic]"

ENV SOFTMAXX_UPSTREAM=mock
EXPOSE 8080
CMD ["softmaxx-gateway", "--host", "0.0.0.0", "--port", "8080"]
