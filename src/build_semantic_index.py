# build_semantic_index.py
# ======================================================
# Build semantic embedding index (Scheme A, no args)
# ======================================================

# build_semantic_index.py
import sys
import json
import torch
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
import os

# =========================
# 🔧 參數從命令列讀取
# =========================
INPUT_JSONL = sys.argv[1]
OUTPUT_INDEX = sys.argv[2]

EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
BATCH_SIZE = 32


def load_jsonl(path):
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data


def main():
    assert os.path.exists(INPUT_JSONL), f"File not found: {INPUT_JSONL}"

    print("📥 Loading dataset...")
    data = load_jsonl(INPUT_JSONL)
    print(f"   Loaded {len(data)} samples")

    texts = [x["Text"] for x in data]
    quads = [x["Quadruplet"] for x in data]
    ids = [x.get("ID", str(i)) for i, x in enumerate(data)]

    print(f"🧠 Loading embedding model: {EMBEDDING_MODEL}")
    model = SentenceTransformer(EMBEDDING_MODEL)

    print("🔨 Encoding sentences...")
    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True
    )

    embeddings = torch.tensor(embeddings, dtype=torch.float32)

    semantic_index = {
        "model_name": EMBEDDING_MODEL,
        "ids": ids,
        "texts": texts,
        "quads": quads,
        "embeddings": embeddings
    }

    output_dir = os.path.dirname(OUTPUT_INDEX)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    torch.save(semantic_index, OUTPUT_INDEX)


    print("✅ Semantic index built successfully!")
    print(f"📦 Saved to: {OUTPUT_INDEX}")
    print(f"   Shape: {embeddings.shape}")


if __name__ == "__main__":
    main()
