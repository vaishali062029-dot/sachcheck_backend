"""Persistence layer.

Primary: MongoDB Atlas via PyMongo's native async API (`AsyncMongoClient`, PyMongo >= 4.10). Motor is being
deprecated by MongoDB in favour of this API, and it integrates directly with FastAPI's asyncio event loop.

Collections
- investigations : one document per investigation; claims + evidence embedded (always read together, atomic updates)
- claims         : denormalised claim index (investigation_id -> investigations.id) for analytics / viral-claim lookup
- sources        : one document per domain seen in evidence (category, times cited, last seen)

Fallback: when MONGODB_URI is unset or unreachable, a local JSON file store is used so development is not blocked.
The active backend is always reported by /api/health. The connection string is never logged.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from pathlib import Path
from typing import Any, Protocol

from app.config import get_settings
from app.models import now_iso, summarize

log = logging.getLogger("sachcheck.db")

INVESTIGATION_VALIDATOR = {
    "$jsonSchema": {
        "bsonType": "object",
        "required": ["id", "created_at", "status", "input_type", "original_input"],
        "properties": {
            "id": {"bsonType": "string"},
            "created_at": {"bsonType": "string"},
            "status": {"enum": ["queued", "extracting", "retrieving", "analyzing", "completed", "failed"]},
            "input_type": {"enum": ["text", "url", "image"]},
            "overall_verdict": {"enum": ["TRUE", "FALSE", "MISLEADING", "UNVERIFIED", None]},
            "claims": {"bsonType": "array"},
        },
    }
}


class Store(Protocol):
    kind: str
    detail: str

    async def create(self, doc: dict) -> None: ...
    async def update(self, inv_id: str, fields: dict) -> None: ...
    async def push_progress(self, inv_id: str, event: dict) -> None: ...
    async def get(self, inv_id: str) -> dict | None: ...
    async def list(self, q: str | None, verdict: str | None, limit: int) -> tuple[list[dict], int]: ...
    async def delete(self, inv_id: str) -> bool: ...
    async def all_docs(self, limit: int = 5000) -> list[dict]: ...
    async def index_claims(self, doc: dict) -> None: ...


async def _ensure_text_index(coll, keys, **opts) -> None:
    """Create a text index; if an older definition with different options exists, replace it."""
    from pymongo.errors import OperationFailure

    try:
        await coll.create_index(keys, **opts)
    except OperationFailure as exc:
        if exc.code not in (85, 86):  # IndexOptionsConflict / IndexKeySpecsConflict
            raise
        async for ix in await coll.list_indexes():
            if "_fts" in ix["key"]:
                await coll.drop_index(ix["name"])
        await coll.create_index(keys, **opts)


class MongoStore:
    kind = "mongodb"

    def __init__(self, uri: str, db_name: str):
        from pymongo import AsyncMongoClient

        self.client = AsyncMongoClient(
            uri, maxPoolSize=20, minPoolSize=0, serverSelectionTimeoutMS=6000, connectTimeoutMS=6000,
            retryWrites=True, appname="sachcheck-ai",
        )
        self.db = self.client[db_name]
        self.inv = self.db["investigations"]
        self.claims = self.db["claims"]
        self.sources = self.db["sources"]
        self.detail = f"MongoDB connected (database '{db_name}')"

    async def init(self) -> None:
        from pymongo import ASCENDING, DESCENDING, TEXT
        from pymongo.errors import CollectionInvalid, OperationFailure

        await self.client.admin.command("ping")
        try:
            await self.db.create_collection("investigations", validator=INVESTIGATION_VALIDATOR)
        except (CollectionInvalid, OperationFailure):
            pass  # already exists
        await self.inv.create_index([("id", ASCENDING)], unique=True)
        await self.inv.create_index([("created_at", DESCENDING)])
        await self.inv.create_index([("status", ASCENDING)])
        await self.inv.create_index([("overall_verdict", ASCENDING)])
        await self.inv.create_index([("analyzed_text", TEXT), ("source_title", TEXT)], default_language="none")
        await self.claims.create_index([("investigation_id", ASCENDING)])
        await self.claims.create_index([("verdict", ASCENDING), ("created_at", DESCENDING)])
        await _ensure_text_index(self.claims, [("normalized", TEXT)], default_language="none",
                                 language_override="text_search_language")  # claims carry language="hi"
        await self.sources.create_index([("domain", ASCENDING)], unique=True)

    async def create(self, doc: dict) -> None:
        await self.inv.insert_one({**doc, "_id": doc["id"]})

    async def update(self, inv_id: str, fields: dict) -> None:
        await self.inv.update_one({"id": inv_id}, {"$set": {**fields, "updated_at": now_iso()}})

    async def push_progress(self, inv_id: str, event: dict) -> None:
        await self.inv.update_one({"id": inv_id}, {"$push": {"progress": event}, "$set": {"updated_at": now_iso()}})

    async def get(self, inv_id: str) -> dict | None:
        return await self.inv.find_one({"id": inv_id}, {"_id": 0})

    async def list(self, q, verdict, limit):
        filt: dict[str, Any] = {}
        if verdict:
            filt["overall_verdict"] = verdict
        if q:
            rx = re.escape(q.strip()[:200])  # truncate BEFORE escaping (no dangling backslash)
            filt["$or"] = [{"analyzed_text": {"$regex": rx, "$options": "i"}},
                           {"source_title": {"$regex": rx, "$options": "i"}},
                           {"original_input": {"$regex": rx, "$options": "i"}},
                           {"claims.normalized": {"$regex": rx, "$options": "i"}}]  # English form of Hindi claims
        total = await self.inv.count_documents(filt)
        cursor = self.inv.find(filt, {"_id": 0, "progress": 0}).sort("created_at", -1).limit(limit)
        return [summarize(d) async for d in cursor], total

    async def delete(self, inv_id: str) -> bool:
        res = await self.inv.delete_one({"id": inv_id})
        await self.claims.delete_many({"investigation_id": inv_id})
        return res.deleted_count > 0

    async def all_docs(self, limit: int = 5000) -> list[dict]:
        cursor = self.inv.find({}, {"_id": 0, "progress": 0}).sort("created_at", -1).limit(limit)
        return [d async for d in cursor]

    async def index_claims(self, doc: dict) -> None:
        from pymongo import UpdateOne

        await self.claims.delete_many({"investigation_id": doc["id"]})
        rows = [{
            "_id": c["id"], "investigation_id": doc["id"], "normalized": c["normalized"], "verdict": c["verdict"],
            "qualifiers": c.get("qualifiers", []), "language": c.get("language"), "created_at": doc["created_at"],
            "evidence_count": len(c.get("evidence", [])),
        } for c in doc.get("claims", [])]
        if rows:
            await self.claims.insert_many(rows)
        ops = []
        for c in doc.get("claims", []):
            for e in c.get("evidence", []):
                ops.append(UpdateOne({"domain": e["domain"]}, {
                    "$set": {"category": e.get("source_category"), "last_seen": doc["created_at"], "publisher": e.get("publisher")},
                    "$inc": {"times_cited": 1}}, upsert=True))
        if ops:
            await self.sources.bulk_write(ops, ordered=False)


class FileStore:
    """Development fallback: JSON file with an asyncio lock and atomic replace."""

    kind = "local_file"

    def __init__(self, path: str, reason: str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = asyncio.Lock()
        self.detail = f"Local file store (development fallback): {reason}"
        self.data: dict[str, dict] = {}
        if self.path.exists():
            try:
                self.data = json.loads(self.path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                log.warning("Local store unreadable; starting empty")

    async def init(self) -> None:
        return None

    def _flush(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.path)

    async def create(self, doc):
        async with self.lock:
            self.data[doc["id"]] = doc
            self._flush()

    async def update(self, inv_id, fields):
        async with self.lock:
            if inv_id in self.data:
                self.data[inv_id].update({**fields, "updated_at": now_iso()})
                self._flush()

    async def push_progress(self, inv_id, event):
        async with self.lock:
            if inv_id in self.data:
                self.data[inv_id].setdefault("progress", []).append(event)
                self._flush()

    async def get(self, inv_id):
        doc = self.data.get(inv_id)
        return json.loads(json.dumps(doc)) if doc else None

    async def list(self, q, verdict, limit):
        docs = sorted(self.data.values(), key=lambda d: d.get("created_at", ""), reverse=True)
        if verdict:
            docs = [d for d in docs if d.get("overall_verdict") == verdict]
        if q:
            ql = q.lower()
            docs = [d for d in docs if ql in (d.get("analyzed_text", "") + " " + (d.get("source_title") or "") + " " + d.get("original_input", "") + " " + " ".join(c.get("normalized", "") for c in d.get("claims", []))).lower()]
        return [summarize(d) for d in docs[:limit]], len(docs)

    async def delete(self, inv_id):
        async with self.lock:
            existed = self.data.pop(inv_id, None) is not None
            self._flush()
            return existed

    async def all_docs(self, limit=5000):
        return list(self.data.values())[:limit]

    async def index_claims(self, doc):
        return None


_store: Store | None = None


async def init_store() -> Store:
    global _store
    s = get_settings()
    if s.mongodb_uri:
        try:
            store = MongoStore(s.mongodb_uri, s.mongodb_db)
            await store.init()
            _store = store
            log.info("Persistence: MongoDB (db=%s)", s.mongodb_db)
            return store
        except Exception as exc:  # never log the URI
            log.error("MongoDB unavailable (%s); falling back to local file store", type(exc).__name__)
            _store = FileStore(s.local_store_path, f"MongoDB connection failed ({type(exc).__name__})")
    else:
        _store = FileStore(s.local_store_path, "MONGODB_URI not configured")
    await _store.init()
    return _store


def get_store() -> Store:
    if _store is None:
        raise RuntimeError("Store not initialised")
    return _store


def set_store(store: Store) -> None:
    """Test hook."""
    global _store
    _store = store
