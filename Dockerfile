FROM nvcr.io/nvidia/tritonserver:24.12-vllm-python-py3

# Install sentence-transformers for the embedding Python backend model
RUN pip install --no-cache-dir sentence-transformers

ENTRYPOINT ["tritonserver"]
CMD ["--model-repository=/models"]
