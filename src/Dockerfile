ARG BASE_IMAGE=vllm/vllm-openai:v0.11.2
FROM ${BASE_IMAGE}

# Port 80 and package installation require root even if a replacement base
# image selects a non-root user.
USER root

ENV LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    PYTHONIOENCODING=utf-8 \
    PYTHONUNBUFFERED=1 \
    MODEL_PATH=/model \
    MODEL_NAME=/model

WORKDIR /app

# Keep the model mount target explicit for runtime compatibility and clarity.
RUN mkdir -p /model && chmod 755 /model

# The selected vLLM base already contains the runtime dependencies. Verify
# them without contacting a package index or changing the tested environment.
RUN python3 -c "import fastapi, httpx, multipart, PIL, uvicorn"

COPY . /app

RUN chmod +x /app/start.sh && \
    find /app -path '*/scripts/*.sh' -exec chmod +x {} +

EXPOSE 80

ENTRYPOINT []
CMD ["/app/start.sh"]
