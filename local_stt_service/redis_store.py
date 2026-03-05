from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

import redis

from .config import settings


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _key(job_id: str) -> str:
    return f"stt:job:{job_id}"


def get_redis(*, decode_responses: bool) -> redis.Redis:
    return redis.Redis.from_url(settings.REDIS_URL, decode_responses=decode_responses)


def create_job(job_id: str, payload: dict[str, Any]) -> None:
    payload = dict(payload)
    payload.setdefault("created_at", _now_iso())
    payload["updated_at"] = _now_iso()
    redis_client = get_redis(decode_responses=True)
    redis_client.set(_key(job_id), json.dumps(payload, ensure_ascii=False))


def get_job(job_id: str) -> dict[str, Any] | None:
    redis_client = get_redis(decode_responses=True)
    raw = redis_client.get(_key(job_id))
    if not raw:
        return None
    return json.loads(raw)


def update_job(job_id: str, **updates: Any) -> dict[str, Any]:
    data = get_job(job_id) or {}
    data.update(updates)
    data["updated_at"] = _now_iso()
    redis_client = get_redis(decode_responses=True)
    redis_client.set(_key(job_id), json.dumps(data, ensure_ascii=False))
    return data
