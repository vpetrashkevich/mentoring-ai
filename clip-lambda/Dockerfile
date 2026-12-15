FROM public.ecr.aws/lambda/python:3.12

# Параметры сборки (можно переопределить: --build-arg MODEL_ID=...)
ARG MODEL_ID=openai/clip-vit-base-patch32
# CPU-сборка torch: в Lambda нет GPU, а CUDA-колёса добавляют несколько ГБ к образу
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu

ENV MODEL_ID=${MODEL_ID} \
    MODEL_PATH=/opt/ml/model \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_DEFAULT_TIMEOUT=120 \
    PIP_ROOT_USER_ACTION=ignore

# Зависимости — отдельным слоем, чтобы правки app.py не вызывали переустановку
COPY requirements.txt  ${LAMBDA_TASK_ROOT}/
RUN pip install --extra-index-url ${TORCH_INDEX_URL} -r ${LAMBDA_TASK_ROOT}/requirements.txt

# Модель запекается в образ в обычную папку MODEL_PATH (без кеша HF Hub).
# Кеш скачивания во /tmp удаляется в том же слое, чтобы веса не хранились дважды.
# chmod: в AWS Lambda код работает не от root, файлы должны быть доступны на чтение всем.
COPY collect_model.py /tmp/collect_model.py
RUN HF_HOME=/tmp/hf python /tmp/collect_model.py && \
    rm -rf /tmp/hf /tmp/collect_model.py && \
    chmod -R a+rX ${MODEL_PATH} && \
    ls -lh ${MODEL_PATH}

# В рантайме — никаких обращений к HuggingFace Hub
ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

COPY app.py config.py clip_encoder.py image_store.py indexer.py vector_store.py index.html fallback.py ${LAMBDA_TASK_ROOT}/

CMD ["app.lambda_handler"]

