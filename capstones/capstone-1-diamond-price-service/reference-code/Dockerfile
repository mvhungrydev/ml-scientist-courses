# AWS's Lambda base image: includes the Lambda runtime and the Runtime Interface Emulator for local tests
FROM public.ecr.aws/lambda/python:3.12

# Install dependencies first so Docker caches this layer when only code changes
COPY pyproject.toml ${LAMBDA_TASK_ROOT}/
COPY src/ ${LAMBDA_TASK_ROOT}/src/
RUN pip install --no-cache-dir ${LAMBDA_TASK_ROOT}

# The trained model travels inside the image: the image *is* the deployable version
COPY model/ ${LAMBDA_TASK_ROOT}/model/
ENV MODEL_DIR=${LAMBDA_TASK_ROOT}/model

CMD ["pricer.handler.handler"]
