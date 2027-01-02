FROM python:3.12-slim AS build
WORKDIR /src
COPY pyproject.toml setup.py README.md LICENSE ./
COPY src ./src
RUN pip wheel --no-cache-dir --no-deps --wheel-dir /wheels .

FROM python:3.12-slim
COPY --from=build /wheels /wheels
RUN pip install --no-cache-dir "$(ls /wheels/*.whl)[gateway,pdf,semantic,shared]" && rm -r /wheels

# Not root. The number, not a name, is what Kubernetes needs for runAsNonRoot.
# /data is the one place it can write, and where relative paths such as
# --cache-snapshot cache.jsonl end up. A new named volume there takes over its owner.
RUN install -d -o 10001 -g 10001 /data
USER 10001:10001
WORKDIR /data

# Needs SOFTMAXX_UPSTREAM: the address of a model server, or "mock" to try it without one.
EXPOSE 8080
CMD ["softmaxx-gateway", "--host", "0.0.0.0", "--port", "8080"]
