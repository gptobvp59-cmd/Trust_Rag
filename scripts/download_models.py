"""Interactive selective model downloader for 8GB RAM CPU environments."""
import argparse
import os
from pathlib import Path


def download_embeddings(target_dir: Path):
    from sentence_transformers import SentenceTransformer

    model_id = "sentence-transformers/all-MiniLM-L6-v2"
    print(f"Downloading {model_id} to {target_dir}...")
    model = SentenceTransformer(model_id, device="cpu")
    model.save(str(target_dir / "all-MiniLM-L6-v2"))
    print("Embedding model saved.")


def download_verifier(target_dir: Path):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    model_id = "cross-encoder/nli-deberta-v3-small"
    print(f"Downloading {model_id} to {target_dir}...")
    tok = AutoTokenizer.from_pretrained(model_id)
    mod = AutoModelForSequenceClassification.from_pretrained(model_id)
    out = target_dir / "nli-deberta-v3-small"
    tok.save_pretrained(str(out))
    mod.save_pretrained(str(out))
    print("Verifier model saved.")


def main():
    parser = argparse.ArgumentParser(description="Download optional local TrustRAG CPU models.")
    parser.add_argument("--embeddings", action="store_true", help="Download all-MiniLM-L6-v2")
    parser.add_argument("--verifier", action="store_true", help="Download nli-deberta-v3-small")
    args = parser.parse_args()

    os.makedirs("models/embeddings", exist_ok=True)
    os.makedirs("models/verifier", exist_ok=True)

    if not args.embeddings and not args.verifier:
        print("No model flags selected. Pass --embeddings and/or --verifier to download.")
        return
    if args.embeddings:
        download_embeddings(Path("models/embeddings"))
    if args.verifier:
        download_verifier(Path("models/verifier"))


if __name__ == "__main__":
    main()
