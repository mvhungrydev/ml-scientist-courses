#!/usr/bin/env bash
# Build the image, push it to ECR, and point the Lambda function at it.
# Usage: scripts/deploy.sh            (tag = model version from model/metadata.json)
set -euo pipefail

REGION="${AWS_REGION:-us-east-1}"
TAG="$(python -c 'import json; print(json.load(open("model/metadata.json"))["model_version"])')"

cd infra
terraform init -input=false
# First deploy: the repository must exist before an image can be pushed to it
terraform apply -input=false -auto-approve -target=aws_ecr_repository.this -var "image_tag=${TAG}"
REPO="$(terraform output -raw ecr_repository_url)"
cd ..

aws ecr get-login-password --region "${REGION}" | docker login --username AWS --password-stdin "${REPO%%/*}"
# --provenance=false: Lambda rejects the multi-manifest images buildx creates by default
docker buildx build --platform linux/arm64 --provenance=false -t "${REPO}:${TAG}" --push .

cd infra
terraform apply -input=false -auto-approve -var "image_tag=${TAG}"
echo "Deployed model ${TAG} → $(terraform output -raw api_url)"
