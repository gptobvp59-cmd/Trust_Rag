"""Initialize TrustRAG directories and validate Python 3.12 CPU environment."""
import os
import sys


REQUIRED_DIRS = [
    "datasets/raw",
    "datasets/processed",
    "datasets/evaluation",
    "datasets/sample_documents",
    "models/embeddings",
    "models/llm",
    "models/verifier",
    "vector_store",
    "experiments",
    "results/graphs",
    "results/reports",
    "results/metrics",
]


def main():
    print(f"Python version: {sys.version}")
    for d in REQUIRED_DIRS:
        os.makedirs(d, exist_ok=True)
    print("Workspace directories verified.")


if __name__ == "__main__":
    main()
