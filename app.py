import os
import pickle
import numpy as np
from pathlib import Path
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from cache import SemanticCache
from cluster import cluster_corpus, get_memberships_for_embedding
from ingest import main as run_ingest

QDRANT_PATH = "./qdrant_storage"
COLLECTION_NAME = "newsgroups"
MODEL_NAME = "all-MiniLM-L6-v2"
SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.85"))

state = {}


def load_or_build():
    if not Path("corpus_meta.pkl").exists():
        print("corpus_meta.pkl not found, running ingest...")
        run_ingest()

    with open("corpus_meta.pkl", "rb") as f:
        meta = pickle.load(f)

    docs = meta["docs"]
    labels = meta["labels"]
    embeddings = meta["embeddings"]

    cluster_results = cluster_corpus(embeddings, docs, labels, n_clusters=15)

    model = SentenceTransformer(MODEL_NAME)
    qdrant = QdrantClient(path=QDRANT_PATH)
    cache = SemanticCache(similarity_threshold=SIMILARITY_THRESHOLD)

    return {
        "model": model,
        "qdrant": qdrant,
        "cache": cache,
        "cluster_results": cluster_results,
        "docs": docs,
        "labels": labels,
        "embeddings": embeddings,
    }


def embed_query(model: SentenceTransformer, query: str) -> np.ndarray:
    return model.encode([query], normalize_embeddings=True)[0]


def search_qdrant(qdrant: QdrantClient, query_embedding: np.ndarray, top_k: int = 3) -> str:
    results = qdrant.search(
        collection_name=COLLECTION_NAME,
        query_vector=query_embedding.tolist(),
        limit=top_k,
    )
    if not results:
        return "No relevant documents found."
    snippets = []
    for h in results:
        text = h.payload.get("text", "")[:300]
        label = h.payload.get("label", "unknown")
        score = round(h.score, 3)
        snippets.append(f"[{label} | score={score}] {text}")
    return "\n\n".join(snippets)


@asynccontextmanager
async def lifespan(app: FastAPI):
    loaded = load_or_build()
    state.update(loaded)
    yield
    state.clear()


app = FastAPI(title="Newsgroups Semantic Search", lifespan=lifespan)


class QueryRequest(BaseModel):
    query: str


@app.post("/query")
async def query_endpoint(req: QueryRequest):
    query = req.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    model = state["model"]
    qdrant = state["qdrant"]
    cache: SemanticCache = state["cache"]
    cluster_results = state["cluster_results"]

    query_embedding = embed_query(model, query)
    memberships = get_memberships_for_embedding(query_embedding, cluster_results)
    dominant_cluster = int(np.argmax(memberships))

    cache_hit = cache.lookup(query_embedding, memberships)

    if cache_hit is not None:
        entry, sim_score = cache_hit
        return {
            "query": query,
            "cache_hit": True,
            "matched_query": entry.query,
            "similarity_score": round(float(sim_score), 4),
            "result": entry.result,
            "dominant_cluster": dominant_cluster,
        }

    result = search_qdrant(qdrant, query_embedding)
    cache.store(query, query_embedding, result, memberships)

    return {
        "query": query,
        "cache_hit": False,
        "matched_query": None,
        "similarity_score": None,
        "result": result,
        "dominant_cluster": dominant_cluster,
    }


@app.get("/cache/stats")
async def cache_stats():
    return state["cache"].stats


@app.delete("/cache")
async def flush_cache():
    state["cache"].flush()
    return {"message": "Cache flushed and stats reset."}
