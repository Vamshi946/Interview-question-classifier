#!/bin/bash
set -e

IMAGE="ghcr.io/vamshi946/interview-question-classifier:latest"
CONTAINER="ml-classifier-ghcr"

echo "Pulling latest Docker image..."
docker pull "$IMAGE"

echo "Stopping existing container..."
docker rm -f "$CONTAINER" 2>/dev/null || true

echo "Starting updated container..."
docker run -d \
  --restart unless-stopped \
  -p 127.0.0.1:8002:8000 \
  --name "$CONTAINER" \
  "$IMAGE"

echo "Deployment completed!"