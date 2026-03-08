# Trademarkia ML Engineer Assignment — 20 Newsgroups Semantic Search

## Project Layout

```
.
├── ingest.py          # Part 1 — clean, embed, store in Qdrant
├── cluster.py         # Part 2 — Fuzzy C-Means clustering
├── cache.py           # Part 3 — semantic cache (no Redis)
├── app.py             # Part 4 — FastAPI service
├── requirements.txt
├── setup.sh           # one-shot setup
├── Dockerfile
└── docker-compose.yml
```

---

## Quick Start (local venv)

```bash
# 1. place dataset (optional — sklearn auto-download is used as fallback)
#    Put 20news-bydate.tar or extracted folder next to these files.

# 2. create env, ingest, cluster, then serve
bash setup.sh

# 3. start the API
source venv/bin/activate
uvicorn app:app --host 0.0.0.0 --port 8000
```

---

## Quick Start (Docker)

```bash
# Pre-build artefacts first (fast cold start)
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python ingest.py && python cluster.py

# Then run via compose
docker compose up --build
```

---

## API Reference

### POST /query
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "space shuttle launch nasa"}'
```
Response:
```json
{
  "query": "space shuttle launch nasa",
  "cache_hit": false,
  "matched_query": null,
  "similarity_score": null,
  "result": "...",
  "dominant_cluster": 7
}
```

### GET /cache/stats
```bash
curl http://localhost:8000/cache/stats
```

### DELETE /cache
```bash
curl -X DELETE http://localhost:8000/cache
```

---

## Design Notes

### Part 1 — Ingest
- **Embedding model**: `all-MiniLM-L6-v2` — 384-dim, fast, strong semantic quality for English short text.
- **Vector store**: Qdrant (local file mode, no server needed).
- **Cleaning**: strips email headers, addresses, URLs, IPs; filters docs < 30 tokens (noise) and truncates at 512 (diminishing returns past that for MiniLM).

### Part 2 — Fuzzy Clustering
- **Algorithm**: Fuzzy C-Means (FCM) implemented from scratch via alternating optimisation.
- **k selection**: silhouette score over a random 3000-doc sample across k ∈ [8, 20]; best k chosen objectively.
- **Why fuzzy**: a post about gun legislation genuinely belongs to both `talk.politics.guns` and `talk.politics.misc`. Hard labels destroy that signal. FCM returns a full membership distribution per document.
- **Dimensionality**: TruncatedSVD to 64 dims before FCM — balances speed against information loss.
- **Boundary cases**: documents with high Shannon entropy across their membership vector sit at cluster edges; these are surfaced in `cluster_analysis.json`.

### Part 3 — Semantic Cache
- **Data structure**: flat list of `CacheEntry` objects + inverted index keyed on dominant cluster.
- **Lookup**: only candidates in the same (or overlapping) cluster are scored — O(cluster_size) not O(N).
- **Similarity**: cosine similarity on normalised L2 embeddings.
- **Threshold** (`SIMILARITY_THRESHOLD`, default 0.85):
  - 0.70 — very permissive; different phrasings of the same topic hit; risk of false positives.
  - 0.85 — balanced; paraphrases hit, genuinely different questions miss.
  - 0.95 — near-exact match only; effectively no semantic benefit over a string hash.
  The threshold is the single tunable that governs the precision/recall trade-off of the cache.
- **No Redis, Memcached, or any caching library** — pure Python dict + list.

### Part 4 — FastAPI
- `lifespan` context manager loads/builds all artefacts once at startup.
- On cache miss the service queries Qdrant and stores the result before returning.
- `SIMILARITY_THRESHOLD` is configurable via environment variable.
