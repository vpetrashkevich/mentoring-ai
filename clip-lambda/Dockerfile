FROM public.ecr.aws/lambda/python:3.12

# Build parameters (can be overridden: --build-arg MODEL_ID=...)
ARG MODEL_ID=openai/clip-vit-base-patch32
# CPU-only torch build: Lambda has no GPU, and CUDA wheels add several GB to the image
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu

ENV MODEL_ID=${MODEL_ID} \
    MODEL_PATH=/opt/ml/model \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_DEFAULT_TIMEOUT=120 \
    PIP_ROOT_USER_ACTION=ignore

# Dependencies go in their own layer, so editing app.py does not trigger a reinstall
COPY requirements.txt  ${LAMBDA_TASK_ROOT}/
RUN pip install --extra-index-url ${TORCH_INDEX_URL} -r ${LAMBDA_TASK_ROOT}/requirements.txt

# The model is baked into the image as a plain folder, MODEL_PATH (no HF Hub cache).
# The download cache in /tmp is removed in the same layer, so the weights are not stored twice.
# chmod: AWS Lambda does not run the code as root, so the files must be readable by everyone.
COPY infra/build/collect_model.py /tmp/collect_model.py
RUN HF_HOME=/tmp/hf python /tmp/collect_model.py && \
    rm -rf /tmp/hf /tmp/collect_model.py && \
    chmod -R a+rX ${MODEL_PATH} && \
    ls -lh ${MODEL_PATH}

# At runtime: no calls to the HuggingFace Hub
ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

COPY common/ ${LAMBDA_TASK_ROOT}/common/
COPY search/ ${LAMBDA_TASK_ROOT}/search/
COPY indexing/ ${LAMBDA_TASK_ROOT}/indexing/

CMD ["search.app.lambda_handler"]

