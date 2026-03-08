import os
import re
import tarfile
import pickle
import numpy as np
from pathlib import Path
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, VectorParams, PointStruct, PayloadSchemaType
)

COLLECTION_NAME = "newsgroups"
EMBEDDING_DIM = 384
QDRANT_PATH = "./qdrant_storage"
EMBEDDINGS_CACHE = "./embeddings_cache.pkl"
TAR_PATH = "./20news-bydate.tar"
DATASET_DIR = "./20news-bydate"


STRIP_HEADERS = [
    "from:", "subject:", "organization:", "lines:", "nntp-posting-host:",
    "x-newsreader:", "message-id:", "references:", "reply-to:",
    "distribution:", "keywords:", "summary:", "expires:", "sender:",
    "newsgroups:", "path:", "xref:", "date:",
]

MIN_TOKENS = 30
MAX_TOKENS = 512


def clean_text(raw: str) -> str:
    lines = raw.splitlines()
    body_lines = []
    in_header = True
    for line in lines:
        if in_header:
            low = line.lower().strip()
            if any(low.startswith(h) for h in STRIP_HEADERS):
                continue
            if low == "":
                in_header = False
                continue
        else:
            body_lines.append(line)

    text = " ".join(body_lines)
    text = re.sub(r"[\w\.-]+@[\w\.-]+", "", text)
    text = re.sub(r"http\S+|www\.\S+", "", text)
    text = re.sub(r"\b\d{1,3}(?:\.\d{1,3}){3}\b", "", text)
    text = re.sub(r"[^a-zA-Z0-9\s\.,!?'\-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_dataset(dataset_dir: str):
    docs, labels, filenames = [], [], []
    base = Path(dataset_dir)
    splits = [d for d in base.iterdir() if d.is_dir()]
    for split_dir in splits:
        for cat_dir in sorted(split_dir.iterdir()):
            if not cat_dir.is_dir():
                continue
            category = cat_dir.name
            for fpath in cat_dir.iterdir():
                if not fpath.is_file():
                    continue
                try:
                    raw = fpath.read_text(encoding="latin-1")
                except Exception:
                    continue
                cleaned = clean_text(raw)
                tokens = cleaned.split()
                if len(tokens) < MIN_TOKENS:
                    continue
                if len(tokens) > MAX_TOKENS:
                    cleaned = " ".join(tokens[:MAX_TOKENS])
                docs.append(cleaned)
                labels.append(category)
                filenames.append(str(fpath))
    return docs, labels, filenames


def extract_tar(tar_path: str, dest: str):
    if not Path(dest).exists():
        print(f"Extracting {tar_path} ...")
        with tarfile.open(tar_path, "r:*") as tf:
            tf.extractall(dest)
        print("Extraction done.")


def embed_corpus(docs, model_name="all-MiniLM-L6-v2", batch_size=256):
    if Path(EMBEDDINGS_CACHE).exists():
        print("Loading cached embeddings...")
        with open(EMBEDDINGS_CACHE, "rb") as f:
            return pickle.load(f)
    model = SentenceTransformer(model_name)
    print(f"Embedding {len(docs)} documents...")
    embeddings = model.encode(
        docs, batch_size=batch_size, show_progress_bar=True,
        normalize_embeddings=True
    )
    with open(EMBEDDINGS_CACHE, "wb") as f:
        pickle.dump(embeddings, f)
    print("Embeddings cached.")
    return embeddings


def build_vector_store(docs, labels, filenames, embeddings):
    client = QdrantClient(path=QDRANT_PATH)
    existing = [c.name for c in client.get_collections().collections]
    if COLLECTION_NAME in existing:
        print(f"Collection '{COLLECTION_NAME}' already exists, skipping upsert.")
        return client

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
    )

    points = []
    for i, (doc, label, fname, emb) in enumerate(
        zip(docs, labels, filenames, embeddings)
    ):
        points.append(
            PointStruct(
                id=i,
                vector=emb.tolist(),
                payload={"text": doc[:500], "label": label, "filename": fname},
            )
        )

    batch_size = 512
    for start in tqdm(range(0, len(points), batch_size), desc="Upserting"):
        client.upsert(
            collection_name=COLLECTION_NAME, points=points[start: start + batch_size]
        )
    print(f"Upserted {len(points)} documents into Qdrant.")
    return client


def main():
    auto_dirs = [
        "./20news-bydate-train",
        "./20news-bydate-test",
        "./20_newsgroups",
    ]
    found_dir = None
    if Path(DATASET_DIR).exists():
        found_dir = DATASET_DIR
    else:
        for d in auto_dirs:
            if Path(d).exists():
                found_dir = d
                break

    if found_dir is None:
        if Path(TAR_PATH).exists():
            extract_tar(TAR_PATH, ".")
            for d in [DATASET_DIR] + auto_dirs:
                if Path(d).exists():
                    found_dir = d
                    break
        else:
            from sklearn.datasets import fetch_20newsgroups
            print("Downloading 20newsgroups via sklearn...")
            data = fetch_20newsgroups(subset="all", remove=("headers", "footers", "quotes"))
            docs_raw = data.data
            labels_raw = [data.target_names[t] for t in data.target]
            docs, labels, filenames = [], [], []
            for i, (raw, label) in enumerate(zip(docs_raw, labels_raw)):
                cleaned = re.sub(r"\s+", " ", raw).strip()
                tokens = cleaned.split()
                if len(tokens) < MIN_TOKENS:
                    continue
                if len(tokens) > MAX_TOKENS:
                    cleaned = " ".join(tokens[:MAX_TOKENS])
                docs.append(cleaned)
                labels.append(label)
                filenames.append(f"sklearn_{i}")
            embeddings = embed_corpus(docs)
            build_vector_store(docs, labels, filenames, embeddings)
            print("Ingest complete (sklearn source).")
            meta = {"docs": docs, "labels": labels, "filenames": filenames, "embeddings": embeddings}
            with open("corpus_meta.pkl", "wb") as f:
                pickle.dump(meta, f)
            return

    print(f"Using dataset dir: {found_dir}")
    docs, labels, filenames = load_dataset(found_dir)
    print(f"Loaded {len(docs)} documents after cleaning.")
    embeddings = embed_corpus(docs)
    build_vector_store(docs, labels, filenames, embeddings)
    meta = {"docs": docs, "labels": labels, "filenames": filenames, "embeddings": embeddings}
    with open("corpus_meta.pkl", "wb") as f:
        pickle.dump(meta, f)
    print("Ingest complete.")


if __name__ == "__main__":
    main()
