from __future__ import annotations

import json
import subprocess
import uuid
import time
from pathlib import Path
from typing import Any, Callable

import os

from faster_whisper import WhisperModel
try:
    from faster_whisper import BatchedInferencePipeline
except Exception:  # pragma: no cover - optional symbol for older faster-whisper builds
    BatchedInferencePipeline = None  # type: ignore[assignment]

from .config import settings
from .redis_store import update_job

_MODEL: WhisperModel | None = None
_BATCH_PIPELINE: Any | None = None


def _get_model() -> WhisperModel:
    global _MODEL
    if _MODEL is not None:
        return _MODEL

    settings.model_dir.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("HF_HOME", str(settings.model_dir))
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")

    _MODEL = WhisperModel(
        settings.MODEL_NAME,
        device=settings.DEVICE,
        compute_type=settings.COMPUTE_TYPE,
        download_root=str(settings.model_dir),
    )
    return _MODEL


def ensure_model_loaded() -> None:
    _get_model()


def _get_batch_pipeline(model: WhisperModel) -> Any | None:
    global _BATCH_PIPELINE
    if not settings.BATCHING_ENABLED:
        return None
    if BatchedInferencePipeline is None:
        return None
    if _BATCH_PIPELINE is not None:
        return _BATCH_PIPELINE
    _BATCH_PIPELINE = BatchedInferencePipeline(model=model)
    return _BATCH_PIPELINE


def _transcribe_with_fallback(
    transcriber: Any,
    audio_path: Path,
    kwargs: dict[str, Any],
) -> tuple[Any, Any]:
    optional_keys = ("beam_size", "temperature", "batch_size", "vad_parameters")
    attempt_kwargs = dict(kwargs)
    while True:
        try:
            return transcriber.transcribe(str(audio_path), **attempt_kwargs)
        except TypeError as exc:
            # Some faster-whisper variants do not accept all decode kwargs.
            message = str(exc)
            dropped_key: str | None = None
            for key in optional_keys:
                if key in attempt_kwargs and f"'{key}'" in message:
                    dropped_key = key
                    break
            if dropped_key is None:
                for key in optional_keys:
                    if key in attempt_kwargs:
                        dropped_key = key
                        break
            if dropped_key is None:
                raise
            attempt_kwargs.pop(dropped_key, None)
        except Exception as exc:
            if not settings.OOM_RETRY_ENABLED or not _looks_like_cuda_oom(exc):
                raise
            # Adaptive fallback for overloaded VRAM: keep the job alive with less aggressive decode.
            if int(attempt_kwargs.get("batch_size") or 1) > 1:
                attempt_kwargs["batch_size"] = 1
                continue
            if int(attempt_kwargs.get("beam_size") or 1) > 1:
                attempt_kwargs["beam_size"] = 1
                continue
            if float(attempt_kwargs.get("temperature") or 0.0) > 0.0:
                attempt_kwargs["temperature"] = 0.0
                continue
            if bool(attempt_kwargs.get("vad_filter")):
                attempt_kwargs["vad_filter"] = False
                attempt_kwargs.pop("vad_parameters", None)
                continue
            raise RuntimeError("CUDA out of memory (adaptive fallback exhausted)") from exc


def _looks_like_cuda_oom(exc: Exception) -> bool:
    message = str(exc or "").strip().lower()
    if not message:
        return False
    return any(
        marker in message
        for marker in (
            "out of memory",
            "cuda failed with error out of memory",
            "cuda error: out of memory",
            "cudnn_status_alloc_failed",
            "not enough memory",
        )
    )


def _probe_audio_stream(path: Path) -> tuple[str | None, int | None, int | None]:
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "a:0",
        "-show_entries",
        "stream=codec_name,sample_rate,channels",
        "-of",
        "json",
        str(path),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        return None, None, None
    try:
        payload = json.loads(result.stdout or "{}")
        streams = payload.get("streams") if isinstance(payload, dict) else None
        if not isinstance(streams, list) or not streams:
            return None, None, None
        first = streams[0] if isinstance(streams[0], dict) else {}
        codec = str(first.get("codec_name") or "").strip() or None
        sample_rate_raw = first.get("sample_rate")
        channels_raw = first.get("channels")
        sample_rate = int(sample_rate_raw) if sample_rate_raw is not None else None
        channels = int(channels_raw) if channels_raw is not None else None
        return codec, sample_rate, channels
    except (ValueError, TypeError):
        return None, None, None


def _is_stt_ready_wav(input_path: Path) -> bool:
    if not settings.NORMALIZE_SKIP_IF_PCM16K_MONO_WAV:
        return False
    if input_path.suffix.lower() != ".wav":
        return False
    codec_name, sample_rate, channels = _probe_audio_stream(input_path)
    if codec_name is None or sample_rate is None or channels is None:
        return False
    if sample_rate != 16000 or channels != 1:
        return False
    return codec_name.startswith("pcm_s16")


def _normalize_audio(input_path: Path) -> tuple[Path, bool]:
    if _is_stt_ready_wav(input_path):
        return input_path, False

    normalized = input_path.with_suffix(".stt.wav")
    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_path),
        "-ac",
        "1",
        "-ar",
        "16000",
        "-f",
        "wav",
        str(normalized),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or "ffmpeg failed")
    return normalized, True


def _assemble_text(lines: list[str]) -> str:
    return "\n".join(line for line in lines if line).strip()


def _looks_like_truncated(duration_seconds: float | None, transcript_text: str) -> bool:
    if not duration_seconds or duration_seconds <= 10:
        return False
    words = [token for token in str(transcript_text or "").split() if token.strip()]
    if len(words) <= 3:
        return True
    normalized_length = len(str(transcript_text or "").strip())
    return normalized_length < max(20, int(duration_seconds * 1.5))


def _quality_retry_allowed(duration_seconds: float | None) -> bool:
    if not settings.QUALITY_RETRY_ENABLED:
        return False
    max_minutes = float(settings.QUALITY_RETRY_MAX_AUDIO_MINUTES or 0.0)
    if max_minutes <= 0:
        return False
    if not duration_seconds or duration_seconds <= 0:
        return False
    return (float(duration_seconds) / 60.0) <= max_minutes


def _run_transcription_pass(
    *,
    model: WhisperModel,
    normalized_path: Path,
    language: str,
    audio_duration_seconds: float | None,
    vad_filter: bool,
    beam_size: int,
    temperature: float,
    started_monotonic: float,
    progress_callback: Callable[[dict[str, Any]], None] | None,
    emit_progress: bool,
) -> dict[str, Any]:
    transcriber: Any = model
    batch_pipeline = _get_batch_pipeline(model)
    if batch_pipeline is not None:
        transcriber = batch_pipeline

    max_temperature = float(settings.MAX_TEMPERATURE or 1.0)
    if max_temperature < 0.0:
        max_temperature = 0.0
    temperature_value = max(0.0, float(temperature))
    if max_temperature > 0.0:
        temperature_value = min(temperature_value, max_temperature)

    transcribe_kwargs: dict[str, Any] = {
        "language": language,
        "vad_filter": vad_filter,
        "vad_parameters": {
            "min_silence_duration_ms": settings.VAD_MIN_SILENCE_MS,
            "speech_pad_ms": settings.VAD_SPEECH_PAD_MS,
        }
        if vad_filter
        else None,
        "beam_size": max(1, int(beam_size)),
        "temperature": temperature_value,
    }
    if batch_pipeline is not None:
        transcribe_kwargs["batch_size"] = max(1, int(settings.BATCH_SIZE))
    segments, _info = _transcribe_with_fallback(transcriber, normalized_path, transcribe_kwargs)
    lines: list[str] = []
    processed_audio_seconds = 0.0
    segments_done = 0
    last_callback = 0.0

    for segment in segments:
        chunk = str(getattr(segment, "text", "") or "").strip()
        if chunk:
            lines.append(chunk)
        try:
            processed_audio_seconds = max(processed_audio_seconds, float(getattr(segment, "end", 0.0) or 0.0))
        except (TypeError, ValueError):
            processed_audio_seconds = max(processed_audio_seconds, 0.0)
        segments_done += 1

        if emit_progress and progress_callback:
            now = time.monotonic()
            interval = max(0.25, float(settings.PROGRESS_CALLBACK_INTERVAL_SEC or 2.5))
            if (now - last_callback) >= interval or segments_done == 1:
                runtime_seconds = max(0.0, now - started_monotonic)
                progress_callback(
                    {
                        "processed_audio_seconds": processed_audio_seconds,
                        "audio_duration_seconds": audio_duration_seconds,
                        "worker_runtime_seconds": runtime_seconds,
                        "partial_transcript_text": _assemble_text(lines),
                        "segments_done": segments_done,
                        "segments_total": None,
                        "language": language,
                        "model": settings.MODEL_NAME,
                        "vad_used": vad_filter,
                        "billable_runtime_seconds": runtime_seconds,
                        "estimated_cost_usd": max(0.0, float(settings.SALAD_STT_HOURLY_RATE_USD or 0.0))
                        * (runtime_seconds / 3600.0),
                        "pricing_profile": str(settings.SALAD_STT_PRICING_PROFILE or "").strip() or None,
                    }
                )
                last_callback = now

    text = _assemble_text(lines)
    if not text:
        raise RuntimeError("empty transcript")

    runtime_seconds = max(0.0, time.monotonic() - started_monotonic)
    return {
        "text": text,
        "processed_audio_seconds": processed_audio_seconds,
        "segments_done": segments_done,
        "runtime_seconds": runtime_seconds,
        "vad_used": vad_filter,
    }


def transcribe_file(
    input_path: Path,
    language: str | None,
    vad: bool | None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    normalized_path: Path | None = None
    normalized_is_temporary = False
    try:
        if not input_path.exists():
            raise RuntimeError("audio file missing")

        normalized_path, normalized_is_temporary = _normalize_audio(input_path)
        model = _get_model()

        duration_seconds = _probe_duration_seconds(normalized_path)
        started_monotonic = time.monotonic()
        language_hint = language or settings.LANGUAGE
        vad_filter = settings.VAD if vad is None else bool(vad)
        primary = _run_transcription_pass(
            model=model,
            normalized_path=normalized_path,
            language=language_hint,
            audio_duration_seconds=duration_seconds,
            vad_filter=vad_filter,
            beam_size=settings.BEAM_SIZE,
            temperature=settings.TEMPERATURE,
            started_monotonic=started_monotonic,
            progress_callback=progress_callback,
            emit_progress=True,
        )
        final = dict(primary)
        quality_retry_used = False

        should_retry_quality = bool(
            _quality_retry_allowed(duration_seconds)
            and _looks_like_truncated(duration_seconds, str(primary.get("text") or ""))
        )
        if should_retry_quality:
            try:
                retry_started = time.monotonic()
                retry = _run_transcription_pass(
                    model=model,
                    normalized_path=normalized_path,
                    language=language_hint,
                    audio_duration_seconds=duration_seconds,
                    vad_filter=bool(settings.QUALITY_RETRY_VAD),
                    beam_size=settings.QUALITY_RETRY_BEAM_SIZE,
                    temperature=settings.QUALITY_RETRY_TEMPERATURE,
                    started_monotonic=retry_started,
                    progress_callback=None,
                    emit_progress=False,
                )
            except Exception:
                retry = None
            if retry is not None:
                primary_text = str(primary.get("text") or "")
                retry_text = str(retry.get("text") or "")
                if (not _looks_like_truncated(duration_seconds, retry_text)) or (len(retry_text) > len(primary_text)):
                    final = dict(retry)
                    quality_retry_used = True
                    final["runtime_seconds"] = max(
                        0.0,
                        float(primary.get("runtime_seconds") or 0.0) + float(retry.get("runtime_seconds") or 0.0),
                    )
                    final["processed_audio_seconds"] = max(
                        float(primary.get("processed_audio_seconds") or 0.0),
                        float(retry.get("processed_audio_seconds") or 0.0),
                    )
                    final["segments_done"] = max(
                        int(primary.get("segments_done") or 0),
                        int(retry.get("segments_done") or 0),
                    )

        text = str(final.get("text") or "").strip()
        processed_audio_seconds = float(final.get("processed_audio_seconds") or 0.0)
        runtime_seconds = max(0.0, float(final.get("runtime_seconds") or 0.0))
        segments_done = int(final.get("segments_done") or 0)
        vad_used = bool(final.get("vad_used"))
        realtime_factor_estimate = (
            processed_audio_seconds / runtime_seconds if runtime_seconds > 0 and processed_audio_seconds > 0 else None
        )
        if progress_callback:
            progress_callback(
                {
                    "processed_audio_seconds": processed_audio_seconds or duration_seconds or 0.0,
                    "audio_duration_seconds": duration_seconds,
                    "worker_runtime_seconds": runtime_seconds,
                    "partial_transcript_text": text,
                    "segments_done": segments_done,
                    "segments_total": segments_done or None,
                    "language": language_hint,
                    "model": settings.MODEL_NAME,
                    "vad_used": vad_used,
                    "quality_retry_used": quality_retry_used,
                    "billable_runtime_seconds": runtime_seconds,
                    "estimated_cost_usd": max(0.0, float(settings.SALAD_STT_HOURLY_RATE_USD or 0.0)) * (runtime_seconds / 3600.0),
                    "pricing_profile": str(settings.SALAD_STT_PRICING_PROFILE or "").strip() or None,
                }
            )

        return {
            "text": text,
            "language": language_hint,
            "duration_seconds": duration_seconds,
            "processed_audio_seconds": processed_audio_seconds or duration_seconds,
            "worker_runtime_seconds": runtime_seconds,
            "realtime_factor_estimate": realtime_factor_estimate,
            "billable_runtime_seconds": runtime_seconds,
            "estimated_cost_usd": max(0.0, float(settings.SALAD_STT_HOURLY_RATE_USD or 0.0)) * (runtime_seconds / 3600.0),
            "pricing_profile": str(settings.SALAD_STT_PRICING_PROFILE or "").strip() or None,
            "model": settings.MODEL_NAME,
            "vad_used": vad_used,
            "quality_retry_used": quality_retry_used,
        }
    finally:
        if normalized_is_temporary and normalized_path and normalized_path.exists():
            normalized_path.unlink(missing_ok=True)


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


def process_audio(job_id: str, file_path: str, language: str | None, vad: bool | None) -> str:
    update_job(job_id, status="running", error=None)

    input_path = Path(file_path)
    try:
        result = transcribe_file(input_path, language, vad)
        text = str(result.get("text") or "").strip()
        update_job(
            job_id,
            status="done",
            text=text,
            error=None,
            model=result.get("model"),
            vad_used=result.get("vad_used"),
            duration_seconds=result.get("duration_seconds"),
            processed_audio_seconds=result.get("processed_audio_seconds"),
            worker_runtime_seconds=result.get("worker_runtime_seconds"),
            realtime_factor_estimate=result.get("realtime_factor_estimate"),
            billable_runtime_seconds=result.get("billable_runtime_seconds"),
            estimated_cost_usd=result.get("estimated_cost_usd"),
            pricing_profile=result.get("pricing_profile"),
        )
        return text
    except Exception as exc:
        update_job(job_id, status="error", error=str(exc))
        raise
    finally:
        if input_path.exists():
            input_path.unlink(missing_ok=True)


def generate_job_id() -> str:
    return uuid.uuid4().hex
