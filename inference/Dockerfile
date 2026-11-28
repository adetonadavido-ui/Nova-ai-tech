# Separate GPU inference service; do not deploy this on the NOVA free web service.
# Pin a tested vLLM image version before production deployment.
FROM vllm/vllm-openai:latest

WORKDIR /opt/nova
COPY entrypoint.sh /opt/nova/entrypoint.sh
COPY validate_adapter_release.py /opt/nova/validate_adapter_release.py
RUN chmod 0755 /opt/nova/entrypoint.sh

ENV NOVA_OPEN_MODEL_ID=Qwen/Qwen3.8-27B
ENV MAX_MODEL_LEN=32768
ENV PORT=8000

EXPOSE 8000
ENTRYPOINT ["/opt/nova/entrypoint.sh"]
