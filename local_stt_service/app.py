from __future__ import annotations

import base64
from datetime import datetime, timezone
import threading
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import subprocess

import requests

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile, status
from fastapi.responses import JSONResponse, PlainTextResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from redis import Redis
from rq import Queue
from rq.registry import FailedJobRegistry

from .config import settings
from .redis_store import create_job, get_job, get_redis, update_job
from .tasks import ensure_model_loaded, generate_job_id, process_audio, transcribe_file

app = FastAPI()
_MODEL_READY = False
_MODEL_ERROR: str | None = None
_MODEL_LOCK = threading.Lock()

REQUESTS_TOTAL = Counter("nimble_stt_requests_total", "Total STT requests", ["endpoint", "status"])
REQUEST_DURATION = Histogram("nimble_stt_request_duration_seconds", "Request duration", ["endpoint"])


def _require_auth(request: Request) -> None:
    token = settings.AUTH_TOKEN.strip()
    if not token:
        return

    auth = request.headers.get("Authorization", "")
    if not auth.startswith("Bearer "):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Missing bearer token")

    provided = auth.replace("Bearer ", "", 1).strip()
    if provided != token:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token")


def _queue(name: str | None = None) -> Queue:
    redis_client: Redis = get_redis(decode_responses=False)
    return Queue(name or settings.QUEUE_NAME, connection=redis_client)


def _probe_duration_seconds(path: Path) -> float | None:
    command = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(path),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        return None
    try:
        return float(result.stdout.strip())
    except ValueError:
        return None


def _select_queue(duration_seconds: float | None) -> str:
    if duration_seconds is None:
        return settings.QUEUE_MID
    minutes = duration_seconds / 60.0
    if minutes < settings.SHORT_MAX_MINUTES:
        return settings.QUEUE_SHORT
    if minutes < settings.MID_MAX_MINUTES:
        return settings.QUEUE_MID
    return settings.QUEUE_LONG


def _extract_salad_job_id(payload: dict[str, Any]) -> str:
    candidates = [
        payload.get("id"),
        payload.get("job_id"),
        ((payload.get("job") or {}).get("id") if isinstance(payload.get("job"), dict) else None),
        ((payload.get("metadata") or {}).get("job_id") if isinstance(payload.get("metadata"), dict) else None),
    ]
    for candidate in candidates:
        value = str(candidate or "").strip()
        if value:
            return value
    return ""


def _stt_callback_url(job_input: dict[str, Any]) -> str | None:
    value = str(job_input.get("progress_callback_url") or "").strip()
    if value:
        return value
    fallback = str(settings.SALAD_STT_PROGRESS_CALLBACK_URL or "").strip()
    return fallback or None


def _emit_stt_progress(
    *,
    callback_url: str | None,
    callback_token: str | None,
    payload: dict[str, Any],
) -> None:
    if not callback_url:
        return
    headers: dict[str, str] = {"Content-Type": "application/json"}
    token = str(callback_token or "").strip()
    if token:
        headers["x-stt-callback-token"] = token
        headers["Authorization"] = f"Bearer {token}"
    try:
        requests.post(callback_url, json=payload, headers=headers, timeout=10)
    except requests.RequestException:
        return


@app.on_event("startup")
def _startup() -> None:
    global _MODEL_READY, _MODEL_ERROR
    settings.inbox_dir.mkdir(parents=True, exist_ok=True)
    settings.model_dir.mkdir(parents=True, exist_ok=True)
    if not settings.PRELOAD_MODEL_ON_START:
        _MODEL_READY = False
        _MODEL_ERROR = None
        return
    with _MODEL_LOCK:
        try:
            ensure_model_loaded()
            _MODEL_READY = True
            _MODEL_ERROR = None
        except Exception as exc:
            _MODEL_READY = False
            _MODEL_ERROR = str(exc)


@app.get("/health")
def health() -> dict[str, str]:
    try:
        get_redis().ping()
    except Exception:
        return {"status": "degraded"}
    return {"status": "ok"}


@app.get("/ready")
def ready() -> dict[str, str]:
    if _MODEL_READY:
        return {"status": "ok"}
    if _MODEL_ERROR:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail={"status": "error", "reason": _MODEL_ERROR})
    raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail={"status": "starting"})


@app.post("/v1/audio/transcriptions")
async def create_transcription(
    request: Request,
    file: UploadFile = File(...),
    language: str | None = None,
    vad: bool | None = None,
    _auth: None = Depends(_require_auth),
) -> dict[str, str]:
    start = datetime.now(timezone.utc)
    try:
        job_id = generate_job_id()
        safe_name = Path(file.filename or f"audio-{job_id}").name
        target = settings.inbox_dir / f"{job_id}-{safe_name}"

        contents = await file.read()
        if not contents:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Empty file")
        target.write_bytes(contents)

        duration_seconds = _probe_duration_seconds(target)
        queue_name = _select_queue(duration_seconds)

        create_job(
            job_id,
            {
                "job_id": job_id,
                "status": "queued",
                "text": None,
                "error": None,
                "language": language or settings.LANGUAGE,
                "queue": queue_name,
                "duration_seconds": duration_seconds,
                "created_at": start.isoformat(),
            },
        )

        q = _queue(queue_name)
        rq_job = q.enqueue(process_audio, job_id, str(target), language, vad)
        REQUESTS_TOTAL.labels(endpoint="create", status="accepted").inc()
        update_job(job_id, rq_job_id=rq_job.id)
        return {"job_id": job_id}
    except HTTPException:
        REQUESTS_TOTAL.labels(endpoint="create", status="error").inc()
        raise
    except Exception as exc:
        REQUESTS_TOTAL.labels(endpoint="create", status="error").inc()
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)) from exc
    finally:
        REQUEST_DURATION.labels(endpoint="create").observe((datetime.now(timezone.utc) - start).total_seconds())


@app.get("/v1/audio/transcriptions/{job_id}")
def get_transcription(
    job_id: str,
    _auth: None = Depends(_require_auth),
) -> dict[str, Any]:
    start = datetime.now(timezone.utc)
    try:
        payload = get_job(job_id)
        if not payload:
            REQUESTS_TOTAL.labels(endpoint="status", status="not_found").inc()
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found")

        status_value = str(payload.get("status") or "")
        rq_job_id = str(payload.get("rq_job_id") or "").strip()
        if status_value in {"queued", "running"} and rq_job_id:
            queue_name = str(payload.get("queue") or settings.QUEUE_NAME)
            q = _queue(queue_name)
            failed_registry = FailedJobRegistry(queue=q)
            if failed_registry.get_job_ids() and rq_job_id in failed_registry.get_job_ids():
                payload = update_job(job_id, status="error", error="rq_failed")

        REQUESTS_TOTAL.labels(endpoint="status", status="ok").inc()
        return {
            "job_id": job_id,
            "status": payload.get("status"),
            "text": payload.get("text"),
            "error": payload.get("error"),
            "updated_at": payload.get("updated_at"),
            "model": payload.get("model"),
            "vad_used": payload.get("vad_used"),
            "processed_audio_seconds": payload.get("processed_audio_seconds"),
            "worker_runtime_seconds": payload.get("worker_runtime_seconds"),
            "realtime_factor_estimate": payload.get("realtime_factor_estimate"),
        }
    finally:
        REQUEST_DURATION.labels(endpoint="status").observe((datetime.now(timezone.utc) - start).total_seconds())


@app.get("/metrics")
def metrics() -> PlainTextResponse:
    data = generate_latest()
    return PlainTextResponse(data.decode("utf-8"), media_type=CONTENT_TYPE_LATEST)


@app.post("/process")
async def process_salad_job(payload: dict[str, Any]) -> JSONResponse:
    global _MODEL_READY, _MODEL_ERROR
    job_input = payload.get("input") if isinstance(payload.get("input"), dict) else payload
    audio_url = str(job_input.get("audio_url") or "").strip() if isinstance(job_input, dict) else ""
    audio_base64 = str(job_input.get("audio_base64") or "").strip() if isinstance(job_input, dict) else ""
    audio_name = str(job_input.get("audio_name") or "").strip() if isinstance(job_input, dict) else ""
    if not audio_url and not audio_base64:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Missing input.audio_url or input.audio_base64")

    language = None
    vad = None
    if isinstance(job_input, dict):
        if job_input.get("language") is not None:
            language = str(job_input.get("language") or "").strip() or None
        if job_input.get("vad") is not None:
            vad = bool(job_input.get("vad"))
    meeting_id = str(job_input.get("meeting_id") or payload.get("meeting_id") or "").strip()
    provider = str(job_input.get("provider") or settings.SALAD_STT_PROVIDER_NAME or "salad_queue").strip() or "salad_queue"
    pricing_profile = str(job_input.get("pricing_profile") or settings.SALAD_STT_PRICING_PROFILE or "").strip() or None
    callback_url = _stt_callback_url(job_input if isinstance(job_input, dict) else {})
    callback_token = str(settings.SALAD_STT_CALLBACK_TOKEN or "").strip() or None
    job_id = _extract_salad_job_id(payload) or str(job_input.get("job_id") or "").strip() or f"unknown:{meeting_id or 'meeting'}"

    suffix = Path(audio_name).suffix or ".bin"
    with NamedTemporaryFile(prefix="salad-stt-", suffix=suffix, delete=False) as temp_file:
        temp_path = Path(temp_file.name)

    try:
        with _MODEL_LOCK:
            if not _MODEL_READY:
                ensure_model_loaded()
                _MODEL_READY = True
                _MODEL_ERROR = None
        if audio_base64:
            try:
                temp_path.write_bytes(base64.b64decode(audio_base64))
            except Exception as exc:
                raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Invalid input.audio_base64: {exc}") from exc
        else:
            response = requests.get(audio_url, stream=True, timeout=120)
            response.raise_for_status()
            with temp_path.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        handle.write(chunk)

        def _progress_hook(update: dict[str, Any]) -> None:
            if not meeting_id:
                return
            callback_payload = {
                "meeting_id": meeting_id,
                "job_id": job_id,
                "provider": provider,
                "processed_audio_seconds": float(update.get("processed_audio_seconds") or 0.0),
                "audio_duration_seconds": update.get("audio_duration_seconds"),
                "worker_runtime_seconds": update.get("worker_runtime_seconds"),
                "partial_transcript_text": update.get("partial_transcript_text"),
                "segments_done": update.get("segments_done"),
                "segments_total": update.get("segments_total"),
                "language": update.get("language"),
                "model": update.get("model"),
                "vad_used": update.get("vad_used"),
                "billable_runtime_seconds": update.get("billable_runtime_seconds"),
                "estimated_cost_usd": update.get("estimated_cost_usd"),
                "pricing_profile": update.get("pricing_profile") or pricing_profile,
            }
            _emit_stt_progress(callback_url=callback_url, callback_token=callback_token, payload=callback_payload)

        result = transcribe_file(temp_path, language, vad, progress_callback=_progress_hook)
        text = str(result.get("text") or "").strip()
        encoded_size = len(text.encode("utf-8"))
        if encoded_size > 10 * 1024 * 1024:
            raise RuntimeError("transcript output exceeds 10MB")
        if meeting_id:
            _emit_stt_progress(
                callback_url=callback_url,
                callback_token=callback_token,
                payload={
                    "meeting_id": meeting_id,
                    "job_id": job_id,
                    "provider": provider,
                    "processed_audio_seconds": result.get("processed_audio_seconds") or result.get("duration_seconds") or 0.0,
                    "audio_duration_seconds": result.get("duration_seconds"),
                    "worker_runtime_seconds": result.get("worker_runtime_seconds"),
                    "partial_transcript_text": text,
                    "segments_done": None,
                    "segments_total": None,
                    "language": result.get("language"),
                    "model": result.get("model"),
                    "vad_used": result.get("vad_used"),
                    "billable_runtime_seconds": result.get("billable_runtime_seconds"),
                    "estimated_cost_usd": result.get("estimated_cost_usd"),
                    "pricing_profile": result.get("pricing_profile") or pricing_profile,
                },
            )
        return JSONResponse(result)
    except requests.RequestException as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)) from exc
    finally:
        temp_path.unlink(missing_ok=True)
