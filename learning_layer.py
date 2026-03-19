from __future__ import annotations

import hashlib
import json
import math
import os
import uuid
from datetime import datetime, timezone
from typing import Any

import chromadb


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class HashEmbeddingFunction:
    """Deterministic local embeddings so replay memory stays fully local."""

    def __init__(self, dimensions: int = 256) -> None:
        self.dimensions = dimensions

    def __call__(self, input: list[str]) -> list[list[float]]:
        embeddings: list[list[float]] = []
        for text in input:
            vector = [0.0] * self.dimensions
            tokens = [token for token in text.lower().replace("/", " ").replace("_", " ").split() if token]
            for token in tokens:
                digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
                index = int(digest[:8], 16) % self.dimensions
                vector[index] += 1.0
            norm = math.sqrt(sum(value * value for value in vector)) or 1.0
            embeddings.append([value / norm for value in vector])
        return embeddings

    def embed_query(self, input: list[str]) -> list[list[float]]:
        return self.__call__(input)

    @staticmethod
    def name() -> str:
        return "hash-embedding"

    @staticmethod
    def build_from_config(config: dict[str, Any]) -> "HashEmbeddingFunction":
        return HashEmbeddingFunction(dimensions=int(config.get("dimensions", 256)))

    def get_config(self) -> dict[str, Any]:
        return {"dimensions": self.dimensions}

    def default_space(self) -> str:
        return "cosine"


class LearningLayer:
    def __init__(self, persist_directory: str | None = None) -> None:
        self.persist_directory = persist_directory or os.getenv("CHROMA_PERSIST_DIR", ".chroma")
        os.makedirs(self.persist_directory, exist_ok=True)
        self.client = chromadb.PersistentClient(path=self.persist_directory)
        self.embedding_function = HashEmbeddingFunction()
        self.trajectory_collection = self.client.get_or_create_collection(
            name="oracle_trajectory_memory",
            embedding_function=self.embedding_function,
            metadata={"hnsw:space": "cosine"},
        )
        self.baseline_collection = self.client.get_or_create_collection(
            name="oracle_baseline_cache",
            embedding_function=self.embedding_function,
            metadata={"hnsw:space": "cosine"},
        )

    def store_baseline(
        self,
        module: str,
        resource: str,
        source_url: str,
        payload: dict[str, Any] | list[Any],
        status: str = "ok",
    ) -> dict[str, Any]:
        record_id = str(uuid.uuid4())
        fetched_at = _utc_now()
        document = json.dumps(
            {
                "resource": resource,
                "source_url": source_url,
                "status": status,
                "payload": payload,
            },
            default=str,
        )
        self.baseline_collection.add(
            ids=[record_id],
            documents=[f"{module} {resource} {document}"],
            metadatas=[
                {
                    "module": module,
                    "resource": resource,
                    "fetched_at": fetched_at,
                    "status": status,
                    "source_url": source_url,
                }
            ],
        )
        return {
            "id": record_id,
            "module": module,
            "resource": resource,
            "fetched_at": fetched_at,
            "status": status,
            "source_url": source_url,
        }

    def get_latest_baseline_summary(self, module: str) -> dict[str, Any]:
        items = self.baseline_collection.get(where={"module": module})
        if not items["ids"]:
            return {}
        combined = list(zip(items["ids"], items["documents"], items["metadatas"]))
        combined.sort(key=lambda entry: entry[2]["fetched_at"], reverse=True)
        latest_by_resource: dict[str, dict[str, Any]] = {}
        for record_id, _doc, metadata in combined:
            resource = metadata["resource"]
            if resource not in latest_by_resource:
                latest_by_resource[resource] = {
                    "id": record_id,
                    "resource": resource,
                    "source_url": metadata["source_url"],
                    "status": metadata["status"],
                    "fetched_at": metadata["fetched_at"],
                }
        last_refreshed = max(item["fetched_at"] for item in latest_by_resource.values())
        return {
            "module": module,
            "last_refreshed": last_refreshed,
            "resources": list(latest_by_resource.values()),
        }

    def find_baseline_matches(
        self,
        module: str,
        field_name: str,
        partial_value: str,
        resource: str | None = None,
        limit: int = 10,
    ) -> list[str]:
        candidates = self.resolve_baseline_candidates(
            module=module,
            field_name=field_name,
            partial_value=partial_value,
            resource=resource,
            limit=limit,
        )
        return [candidate["value"] for candidate in candidates]

    def resolve_baseline_candidates(
        self,
        module: str,
        field_name: str,
        partial_value: str,
        resource: str | None = None,
        match_mode: str = "token_ci",
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        items = self.baseline_collection.get(where={"module": module})
        if not items["ids"]:
            return []

        lowered_partial = partial_value.strip().lower()
        if not lowered_partial:
            return []
        tokens = [token for token in lowered_partial.split() if token]

        matches: dict[str, dict[str, Any]] = {}
        combined = list(zip(items["documents"], items["metadatas"]))
        combined.sort(key=lambda entry: entry[1]["fetched_at"], reverse=True)
        for document, metadata in combined:
            if resource and metadata["resource"] != resource:
                continue
            try:
                payload = json.loads(document.split(" ", 2)[2])
            except (IndexError, json.JSONDecodeError):
                continue
            raw_payload = payload.get("payload")
            if isinstance(raw_payload, dict):
                raw_items = raw_payload.get("items", [])
            elif isinstance(raw_payload, list):
                raw_items = raw_payload
            else:
                raw_items = []

            for item in raw_items:
                if not isinstance(item, dict):
                    continue
                value = item.get(field_name)
                if not isinstance(value, str):
                    continue
                score = self._score_candidate_match(
                    candidate=value,
                    partial_value=lowered_partial,
                    tokens=tokens,
                    match_mode=match_mode,
                )
                if score <= 0:
                    continue
                existing = matches.get(value)
                if not existing or score > existing["score"]:
                    matches[value] = {
                        "value": value,
                        "score": score,
                        "item": item,
                    }

        ranked = sorted(
            matches.values(),
            key=lambda item: (-item["score"], item["value"]),
        )
        return ranked[:limit]

    @staticmethod
    def _score_candidate_match(candidate: str, partial_value: str, tokens: list[str], match_mode: str) -> float:
        lowered_value = candidate.lower()
        if match_mode == "exact_ci":
            return 100.0 if lowered_value == partial_value else 0.0
        if match_mode == "startswith_ci":
            return 95.0 if lowered_value.startswith(partial_value) else 0.0
        if match_mode == "endswith_ci":
            return 95.0 if lowered_value.endswith(partial_value) else 0.0
        if match_mode == "contains_ci":
            return 90.0 if partial_value in lowered_value else 0.0

        if not tokens:
            return 0.0
        if not all(token in lowered_value for token in tokens):
            return 0.0

        score = 70.0
        if lowered_value == partial_value:
            score = 100.0
        elif lowered_value.startswith(partial_value):
            score = 92.0
        elif lowered_value.endswith(partial_value):
            score = 90.0
        elif partial_value in lowered_value:
            score = 88.0
        score += min(10.0, len(tokens) * 2.0)
        return min(score, 99.0)

    def store_trajectory(
        self,
        query: str,
        module: str,
        plan: dict[str, Any],
        execution_result: dict[str, Any],
        final_response: dict[str, Any],
        feedback: str,
        reward: int,
        hallucination_score: int,
        verification_confidence: int,
        baseline_used: str | None,
        replay_used: bool,
    ) -> dict[str, Any]:
        record_id = str(uuid.uuid4())
        stored_at = _utc_now()
        payload = {
            "query": query,
            "module": module,
            "plan": plan,
            "execution_result": execution_result,
            "final_response": final_response,
            "feedback": feedback,
            "reward": reward,
            "hallucination_score": hallucination_score,
            "verification_confidence": verification_confidence,
            "baseline_used": baseline_used,
            "replay_used": replay_used,
            "stored_at": stored_at,
        }
        self.trajectory_collection.add(
            ids=[record_id],
            documents=[json.dumps(payload, default=str)],
            metadatas=[
                {
                    "module": module,
                    "reward": reward,
                    "hallucination_score": hallucination_score,
                    "verification_confidence": verification_confidence,
                    "baseline_used": baseline_used or "",
                    "stored_at": stored_at,
                    "verified": verification_confidence >= 90,
                }
            ],
        )
        return {"trajectory_id": record_id, "stored_at": stored_at}

    def find_similar_trajectory(self, query: str, module: str, threshold: float = 85.0) -> dict[str, Any] | None:
        results = self.trajectory_collection.query(
            query_texts=[query],
            n_results=5,
            where={"module": module},
        )
        ids = results.get("ids", [[]])[0]
        distances = results.get("distances", [[]])[0]
        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        for trajectory_id, distance, document, metadata in zip(ids, distances, documents, metadatas):
            similarity = max(0.0, min(100.0, (1 - (distance / 2)) * 100))
            if similarity < threshold:
                continue
            if not metadata.get("verified"):
                continue
            payload = json.loads(document)
            return {
                "trajectory_id": trajectory_id,
                "similarity": similarity,
                "plan": payload["plan"],
                "execution_result": payload["execution_result"],
                "final_response": payload["final_response"],
                "baseline_used": payload.get("baseline_used"),
            }
        return None
