set -e
for method in cublas tiled faiss; do python src/gpu.py "$method"; done
