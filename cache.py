import numpy as np
import time
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any
from collections import defaultdict


SIMILARITY_THRESHOLD = 0.85


@dataclass
class CacheEntry:
    query: str
    embedding: np.ndarray
    result: str
    dominant_cluster: int
    cluster_memberships: np.ndarray
    timestamp: float = field(default_factory=time.time)
    hit_count: int = 0


class SemanticCache:
    def __init__(self, similarity_threshold: float = SIMILARITY_THRESHOLD):
        self.threshold = similarity_threshold
        self._entries: List[CacheEntry] = []
        self._cluster_index: Dict[int, List[int]] = defaultdict(list)
        self._hit_count = 0
        self._miss_count = 0

    def _cosine_sim(self, a: np.ndarray, b: np.ndarray) -> float:
        a_norm = a / (np.linalg.norm(a) + 1e-10)
        b_norm = b / (np.linalg.norm(b) + 1e-10)
        return float(np.dot(a_norm, b_norm))

    def _get_dominant_cluster(self, memberships: np.ndarray) -> int:
        return int(np.argmax(memberships))

    def lookup(
        self, query_embedding: np.ndarray, cluster_memberships: np.ndarray
    ) -> Optional[tuple]:
        if not self._entries:
            return None

        dominant_cluster = self._get_dominant_cluster(cluster_memberships)

        candidate_indices = set(self._cluster_index.get(dominant_cluster, []))

        for c_idx, shared_mass in self._get_overlapping_clusters(cluster_memberships):
            if shared_mass > 0.2:
                candidate_indices.update(self._cluster_index.get(c_idx, []))

        if not candidate_indices:
            candidate_indices = set(range(len(self._entries)))

        best_sim = -1.0
        best_entry_idx = None

        for idx in candidate_indices:
            if idx >= len(self._entries):
                continue
            entry = self._entries[idx]
            sim = self._cosine_sim(query_embedding, entry.embedding)
            if sim > best_sim:
                best_sim = sim
                best_entry_idx = idx

        if best_sim >= self.threshold and best_entry_idx is not None:
            self._hit_count += 1
            self._entries[best_entry_idx].hit_count += 1
            entry = self._entries[best_entry_idx]
            return entry, best_sim

        return None

    def _get_overlapping_clusters(self, memberships: np.ndarray):
        sorted_idx = np.argsort(-memberships)
        return [(int(i), float(memberships[i])) for i in sorted_idx if memberships[i] > 0.1]

    def store(
        self,
        query: str,
        query_embedding: np.ndarray,
        result: str,
        cluster_memberships: np.ndarray,
    ) -> CacheEntry:
        dominant_cluster = self._get_dominant_cluster(cluster_memberships)
        entry = CacheEntry(
            query=query,
            embedding=query_embedding.copy(),
            result=result,
            dominant_cluster=dominant_cluster,
            cluster_memberships=cluster_memberships.copy(),
        )
        entry_idx = len(self._entries)
        self._entries.append(entry)

        for c_idx, mass in self._get_overlapping_clusters(cluster_memberships):
            if mass > 0.15:
                self._cluster_index[c_idx].append(entry_idx)

        self._miss_count += 1
        return entry

    def flush(self):
        self._entries.clear()
        self._cluster_index.clear()
        self._hit_count = 0
        self._miss_count = 0

    @property
    def stats(self) -> Dict[str, Any]:
        total = self._hit_count + self._miss_count
        return {
            "total_entries": len(self._entries),
            "hit_count": self._hit_count,
            "miss_count": self._miss_count,
            "hit_rate": round(self._hit_count / total, 4) if total > 0 else 0.0,
        }

    def set_threshold(self, threshold: float):
        self.threshold = max(0.0, min(1.0, threshold))
