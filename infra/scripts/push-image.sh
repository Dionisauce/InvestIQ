#!/usr/bin/env bash
# Push investiq-engine:<tag> to the ECR repository Terraform created.
# Needs AWS_PROFILE and AWS_REGION in the environment. Usage: push-image.sh <tag>
set -euo pipefail

tag="${1:?usage: push-image.sh <tag>}"
: "${AWS_PROFILE:?set AWS_PROFILE}"
: "${AWS_REGION:?set AWS_REGION}"

root="$(git rev-parse --show-toplevel)"
repo="$(terraform -chdir="$root/infra/terraform" output -raw ecr_repository_url)"
registry="${repo%%/*}"

aws ecr get-login-password --region "$AWS_REGION" | docker login --username AWS --password-stdin "$registry"
docker tag "investiq-engine:${tag}" "${repo}:${tag}"
docker push "${repo}:${tag}"
