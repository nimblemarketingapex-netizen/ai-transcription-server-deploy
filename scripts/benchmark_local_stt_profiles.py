#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import shlex
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests


DEFAULT_AUDIO_FILES = [
    "server/data/uploads/3a86e1b2-535d-4eb3-b778-6ec2fcbb3ab6.wav",
    "server/data/uploads/1e9b3df7-819c-496e-95a2-81b32757b4c9.wav",
    "server/data/uploads/1058db1e-4783-490f-967b-e443ecfe2035.wav",
    "server/data/uploads/217dd3c4-448c-4ae9-aa9a-8ee6117260ee.wav",
]

PROFILE_OVERRIDES: dict[str, dict[str, str]] = {
    "p0": {},
    "p1": {
        "MODEL_NAME": "turbo",
        "COMPUTE_TYPE": "float16",
        "BEAM_SIZE": "5",
        "TEMPERATURE": "0.0",
        "VAD": "1",
        "VAD_MIN_SILENCE_MS": "650",
        "VAD_SPEECH_PAD_MS": "350",
        "BATCHING_ENABLED": "0",
        "BATCH_SIZE": "1",
    },
    "p2": {
        "MODEL_NAME": "turbo",
        "COMPUTE_TYPE": "int8_float16",
        "BEAM_SIZE": "5",
        "TEMPERATURE": "0.0",
        "VAD": "1",
        "VAD_MIN_SILENCE_MS": "650",
        "VAD_SPEECH_PAD_MS": "350",
        "BATCHING_ENABLED": "0",
        "BATCH_SIZE": "1",
    },
    "p3": {
        "MODEL_NAME": "turbo",
        "COMPUTE_TYPE": "float16",
        "BEAM_SIZE": "5",
        "TEMPERATURE": "0.6",
        "VAD": "1",
        "VAD_MIN_SILENCE_MS": "650",
        "VAD_SPEECH_PAD_MS": "350",
        "BATCHING_ENABLED": "0",
        "BATCH_SIZE": "1",
    },
    "p4": {
        "MODEL_NAME": "turbo",
        "COMPUTE_TYPE": "int8_float16",
        "BEAM_SIZE": "5",
        "TEMPERATURE": "0.0",
        "VAD": "1",
        "VAD_MIN_SILENCE_MS": "650",
        "VAD_SPEECH_PAD_MS": "350",
        "BATCHING_ENABLED": "1",
        "BATCH_SIZE": "2",
    },
}


@dataclass
class RunResult:
    profile: str
    attempt: int
    audio_path: str
    audio_seconds: float
    status: str
    status_class: str
    error_code: str | None
    error_detail: str | None
    wall_seconds: float
    rtf: float | None
    chars: int
    words: int
    chars_per_min: float | None
    transcript_text: str
    truncated_suspected: bool
    model: str | None
    vad_used: bool | None
    processed_audio_seconds: float | None
    worker_runtime_seconds: float | None
    realtime_factor_estimate: float | None


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _parse_env(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    values: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip()
    return values


def _default_endpoint() -> str:
    env = _parse_env(_repo_root() / "server/.env")
    endpoint = str(env.get("LOCAL_STT_ENDPOINT") or "").strip()
    if not endpoint:
        raise RuntimeError("LOCAL_STT_ENDPOINT is not set in server/.env; pass --endpoint explicitly")
    return endpoint.rstrip("/")


def _default_token() -> str | None:
    env = _parse_env(_repo_root() / "server/.env")
    token = str(env.get("LOCAL_STT_TOKEN") or "").strip()
    return token or None


def _ffprobe_duration_seconds(audio_path: Path) -> float:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(audio_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {audio_path}: {result.stderr.strip()}")
    try:
        return max(0.0, float(result.stdout.strip()))
    except ValueError as exc:
        raise RuntimeError(f"ffprobe returned invalid duration for {audio_path}") from exc


def _looks_like_truncated_transcript(audio_seconds: float, transcript_text: str) -> bool:
    if audio_seconds <= 10:
        return False
    words = [token for token in str(transcript_text or "").split() if token.strip()]
    if len(words) <= 3:
        return True
    normalized_length = len(str(transcript_text or "").strip())
    return normalized_length < max(20, int(audio_seconds * 1.5))


def _optional_float(payload: dict[str, Any], key: str) -> float | None:
    raw = payload.get(key)
    if raw is None:
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def _optional_bool(payload: dict[str, Any], key: str) -> bool | None:
    raw = payload.get(key)
    if raw is None:
        return None
    if isinstance(raw, bool):
        return raw
    value = str(raw).strip().lower()
    if value in {"1", "true", "yes"}:
        return True
    if value in {"0", "false", "no"}:
        return False
    return None


def _ssh_run(
    *,
    ssh_target: str,
    ssh_password: str,
    remote_command: str,
    timeout_sec: int = 60,
) -> subprocess.CompletedProcess[str]:
    command = [
        "sshpass",
        "-p",
        ssh_password,
        "ssh",
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-o",
        "ConnectTimeout=8",
        ssh_target,
        remote_command,
    ]
    return subprocess.run(command, capture_output=True, text=True, timeout=timeout_sec)


class RemoteProfileManager:
    def __init__(
        self,
        *,
        ssh_target: str,
        ssh_password: str,
        remote_env_file: str,
        remote_restart_cmd: str,
    ) -> None:
        self._ssh_target = ssh_target
        self._ssh_password = ssh_password
        self._remote_env_file = remote_env_file
        self._remote_restart_cmd = remote_restart_cmd
        stamp = int(time.time())
        self._remote_backup_file = f"/tmp/nimble-stt.env.backup.{stamp}"
        self._prepared = False

    def prepare(self) -> None:
        command = (
            f"set -euo pipefail; "
            f"test -f {shlex.quote(self._remote_env_file)}; "
            f"cp {shlex.quote(self._remote_env_file)} {shlex.quote(self._remote_backup_file)}"
        )
        result = _ssh_run(
            ssh_target=self._ssh_target,
            ssh_password=self._ssh_password,
            remote_command=command,
            timeout_sec=60,
        )
        if result.returncode != 0:
            raise RuntimeError(
                "Failed to create remote env backup:\n"
                f"stdout: {result.stdout.strip()}\n"
                f"stderr: {result.stderr.strip()}"
            )
        self._prepared = True

    def apply_profile(self, profile_name: str, overrides: dict[str, str]) -> None:
        if not self._prepared:
            raise RuntimeError("RemoteProfileManager.prepare() must be called first")

        if profile_name == "p0":
            command = (
                f"set -euo pipefail; "
                f"cp {shlex.quote(self._remote_backup_file)} {shlex.quote(self._remote_env_file)}"
            )
            result = _ssh_run(
                ssh_target=self._ssh_target,
                ssh_password=self._ssh_password,
                remote_command=command,
                timeout_sec=60,
            )
            if result.returncode != 0:
                raise RuntimeError(
                    f"Failed to restore baseline profile on remote host:\n"
                    f"stdout: {result.stdout.strip()}\n"
                    f"stderr: {result.stderr.strip()}"
                )
            return

        payload = json.dumps(overrides, ensure_ascii=True)
        command = f"""python3 - <<'PY'
from pathlib import Path
import json

env_path = Path({self._remote_env_file!r})
overrides = json.loads({payload!r})
raw_lines = env_path.read_text(encoding="utf-8").splitlines()
out_lines: list[str] = []
seen: set[str] = set()

for line in raw_lines:
    stripped = line.strip()
    if not stripped or stripped.startswith("#") or "=" not in line:
        out_lines.append(line)
        continue
    key, _value = line.split("=", 1)
    normalized_key = key.strip()
    if normalized_key in overrides:
        out_lines.append(f"{{normalized_key}}={{overrides[normalized_key]}}")
        seen.add(normalized_key)
    else:
        out_lines.append(line)

for key, value in overrides.items():
    if key not in seen and not any(
        (("=" in line) and (line.split("=", 1)[0].strip() == key))
        for line in raw_lines
    ):
        out_lines.append(f"{{key}}={{value}}")

env_path.write_text("\\n".join(out_lines) + "\\n", encoding="utf-8")
PY"""
        result = _ssh_run(
            ssh_target=self._ssh_target,
            ssh_password=self._ssh_password,
            remote_command=command,
            timeout_sec=60,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"Failed to apply profile {profile_name} on remote host:\n"
                f"stdout: {result.stdout.strip()}\n"
                f"stderr: {result.stderr.strip()}"
            )

    def restart_services(self) -> None:
        command = f"set -euo pipefail; {self._remote_restart_cmd}"
        result = _ssh_run(
            ssh_target=self._ssh_target,
            ssh_password=self._ssh_password,
            remote_command=command,
            timeout_sec=120,
        )
        if result.returncode != 0:
            raise RuntimeError(
                "Failed to restart remote STT services:\n"
                f"stdout: {result.stdout.strip()}\n"
                f"stderr: {result.stderr.strip()}"
            )

    def restore(self) -> None:
        if not self._prepared:
            return
        command = (
            f"set -euo pipefail; "
            f"if test -f {shlex.quote(self._remote_backup_file)}; then "
            f"cp {shlex.quote(self._remote_backup_file)} {shlex.quote(self._remote_env_file)}; "
            f"{self._remote_restart_cmd}; "
            f"rm -f {shlex.quote(self._remote_backup_file)}; "
            f"fi"
        )
        _ssh_run(
            ssh_target=self._ssh_target,
            ssh_password=self._ssh_password,
            remote_command=command,
            timeout_sec=180,
        )


def _wait_for_health(endpoint: str, timeout_sec: int) -> None:
    health_url = f"{endpoint.rstrip('/')}/health"
    deadline = time.monotonic() + max(10, timeout_sec)
    last_error: str | None = None
    while time.monotonic() < deadline:
        try:
            response = requests.get(health_url, timeout=5)
            if response.status_code == 200:
                return
            last_error = f"health returned {response.status_code}: {response.text[:200]}"
        except requests.RequestException as exc:
            last_error = str(exc)
        time.sleep(2.0)
    raise RuntimeError(f"STT endpoint did not become healthy in time: {last_error or 'unknown error'}")


def _submit_and_wait(
    *,
    endpoint: str,
    token: str | None,
    audio_path: Path,
    audio_seconds: float,
    language: str,
    vad: bool,
    poll_sec: float,
    timeout_sec: int,
) -> RunResult:
    headers: dict[str, str] = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    submit_url = f"{endpoint.rstrip('/')}/v1/audio/transcriptions"
    status_url_prefix = f"{endpoint.rstrip('/')}/v1/audio/transcriptions"
    started_at = time.monotonic()
    try:
        size_mb = max(1.0, float(audio_path.stat().st_size) / (1024.0 * 1024.0))
    except OSError:
        size_mb = 1.0
    submit_timeout = max(120.0, min(1200.0, size_mb * 20.0))
    with audio_path.open("rb") as stream:
        try:
            submit = requests.post(
                submit_url,
                data={"language": language, "vad": "true" if vad else "false"},
                files={"file": (audio_path.name, stream, "application/octet-stream")},
                headers=headers,
                timeout=submit_timeout,
            )
        except requests.RequestException as exc:
            elapsed = time.monotonic() - started_at
            return RunResult(
                profile="",
                attempt=0,
                audio_path=str(audio_path),
                audio_seconds=audio_seconds,
                status="error",
                status_class="error",
                error_code="submit_transport_error",
                error_detail=str(exc),
                wall_seconds=elapsed,
                rtf=(audio_seconds / elapsed) if elapsed > 0 and audio_seconds > 0 else None,
                chars=0,
                words=0,
                chars_per_min=None,
                transcript_text="",
                truncated_suspected=False,
                model=None,
                vad_used=None,
                processed_audio_seconds=None,
                worker_runtime_seconds=None,
                realtime_factor_estimate=None,
            )
    if submit.status_code >= 300:
        elapsed = time.monotonic() - started_at
        detail = submit.text.strip() or f"submit_failed_{submit.status_code}"
        return RunResult(
            profile="",
            attempt=0,
            audio_path=str(audio_path),
            audio_seconds=audio_seconds,
            status="error",
            status_class="error",
            error_code="submit_error",
            error_detail=detail,
            wall_seconds=elapsed,
            rtf=(audio_seconds / elapsed) if elapsed > 0 and audio_seconds > 0 else None,
            chars=0,
            words=0,
            chars_per_min=None,
            transcript_text="",
            truncated_suspected=False,
            model=None,
            vad_used=None,
            processed_audio_seconds=None,
            worker_runtime_seconds=None,
            realtime_factor_estimate=None,
        )

    body = submit.json()
    job_id = str(body.get("job_id") or "").strip()
    if not job_id:
        elapsed = time.monotonic() - started_at
        return RunResult(
            profile="",
            attempt=0,
            audio_path=str(audio_path),
            audio_seconds=audio_seconds,
            status="error",
            status_class="error",
            error_code="submit_error",
            error_detail=f"Missing job_id in response: {body!r}",
            wall_seconds=elapsed,
            rtf=(audio_seconds / elapsed) if elapsed > 0 and audio_seconds > 0 else None,
            chars=0,
            words=0,
            chars_per_min=None,
            transcript_text="",
            truncated_suspected=False,
            model=None,
            vad_used=None,
            processed_audio_seconds=None,
            worker_runtime_seconds=None,
            realtime_factor_estimate=None,
        )

    deadline = time.monotonic() + max(30, timeout_sec)
    last_payload: dict[str, Any] = {"status": "queued"}
    while time.monotonic() < deadline:
        try:
            response = requests.get(f"{status_url_prefix}/{job_id}", headers=headers, timeout=30)
        except requests.RequestException as exc:
            elapsed = time.monotonic() - started_at
            return RunResult(
                profile="",
                attempt=0,
                audio_path=str(audio_path),
                audio_seconds=audio_seconds,
                status="error",
                status_class="error",
                error_code="status_transport_error",
                error_detail=str(exc),
                wall_seconds=elapsed,
                rtf=(audio_seconds / elapsed) if elapsed > 0 and audio_seconds > 0 else None,
                chars=0,
                words=0,
                chars_per_min=None,
                transcript_text="",
                truncated_suspected=False,
                model=None,
                vad_used=None,
                processed_audio_seconds=None,
                worker_runtime_seconds=None,
                realtime_factor_estimate=None,
            )
        if response.status_code >= 300:
            elapsed = time.monotonic() - started_at
            detail = response.text.strip() or f"status_failed_{response.status_code}"
            return RunResult(
                profile="",
                attempt=0,
                audio_path=str(audio_path),
                audio_seconds=audio_seconds,
                status="error",
                status_class="error",
                error_code="status_error",
                error_detail=detail,
                wall_seconds=elapsed,
                rtf=(audio_seconds / elapsed) if elapsed > 0 and audio_seconds > 0 else None,
                chars=0,
                words=0,
                chars_per_min=None,
                transcript_text="",
                truncated_suspected=False,
                model=None,
                vad_used=None,
                processed_audio_seconds=None,
                worker_runtime_seconds=None,
                realtime_factor_estimate=None,
            )
        last_payload = response.json()
        status = str(last_payload.get("status") or "").strip().lower()
        if status in {"done", "error"}:
            break
        time.sleep(max(0.25, poll_sec))
    else:
        elapsed = time.monotonic() - started_at
        return RunResult(
            profile="",
            attempt=0,
            audio_path=str(audio_path),
            audio_seconds=audio_seconds,
            status="error",
            status_class="error",
            error_code="stt_timeout",
            error_detail="timeout waiting for done/error status",
            wall_seconds=elapsed,
            rtf=(audio_seconds / elapsed) if elapsed > 0 and audio_seconds > 0 else None,
            chars=0,
            words=0,
            chars_per_min=None,
            transcript_text="",
            truncated_suspected=False,
            model=None,
            vad_used=None,
            processed_audio_seconds=None,
            worker_runtime_seconds=None,
            realtime_factor_estimate=None,
        )

    elapsed = time.monotonic() - started_at
    status = str(last_payload.get("status") or "").strip().lower()
    transcript_text = str(last_payload.get("text") or "").strip()
    chars = len(transcript_text)
    words = len([part for part in transcript_text.split() if part.strip()])
    chars_per_min = (chars / (audio_seconds / 60.0)) if audio_seconds > 0 else None
    truncated = bool(status == "done" and _looks_like_truncated_transcript(audio_seconds, transcript_text))

    status_class = status or "error"
    error_code: str | None = None
    error_detail: str | None = None
    if status == "error":
        status_class = "error"
        error_code = "stt_error"
        error_detail = str(last_payload.get("error") or "stt error").strip()
    elif truncated:
        status_class = "partial_error"
        error_code = "stt_truncated_suspected"
        error_detail = "transcript failed truncation heuristic"

    return RunResult(
        profile="",
        attempt=0,
        audio_path=str(audio_path),
        audio_seconds=audio_seconds,
        status=status or "error",
        status_class=status_class,
        error_code=error_code,
        error_detail=error_detail,
        wall_seconds=elapsed,
        rtf=(audio_seconds / elapsed) if elapsed > 0 and audio_seconds > 0 else None,
        chars=chars,
        words=words,
        chars_per_min=chars_per_min,
        transcript_text=transcript_text,
        truncated_suspected=truncated,
        model=str(last_payload.get("model") or "").strip() or None,
        vad_used=_optional_bool(last_payload, "vad_used"),
        processed_audio_seconds=_optional_float(last_payload, "processed_audio_seconds"),
        worker_runtime_seconds=_optional_float(last_payload, "worker_runtime_seconds"),
        realtime_factor_estimate=_optional_float(last_payload, "realtime_factor_estimate"),
    )


def _aggregate(runs: list[RunResult]) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[RunResult]] = {}
    for run in runs:
        grouped.setdefault(run.profile, []).append(run)

    summary: dict[str, dict[str, Any]] = {}
    for profile, items in grouped.items():
        done_items = [item for item in items if item.status == "done" and item.status_class == "done"]
        issue_items = [item for item in items if item.status_class in {"error", "partial_error"}]
        error_items = [item for item in items if item.status_class == "error"]
        partial_items = [item for item in items if item.status_class == "partial_error"]
        long_item = max(items, key=lambda item: item.audio_seconds)
        long_rtf = (
            float(long_item.rtf)
            if long_item.rtf is not None and long_item.status == "done" and long_item.status_class == "done"
            else 0.0
        )
        avg_rtf = (
            sum(item.rtf for item in done_items if item.rtf is not None) / len(done_items)
            if done_items
            else 0.0
        )
        avg_chars_per_min = (
            sum(item.chars_per_min for item in done_items if item.chars_per_min is not None) / len(done_items)
            if done_items
            else 0.0
        )
        pass_gate = (len(issue_items) == 0) and (long_rtf >= 8.0)
        summary[profile] = {
            "runs_total": len(items),
            "runs_done_clean": len(done_items),
            "runs_error": len(error_items),
            "runs_partial_error": len(partial_items),
            "issues_total": len(issue_items),
            "avg_rtf_clean": round(avg_rtf, 3),
            "avg_chars_per_min_clean": round(avg_chars_per_min, 3),
            "long_file_rtf": round(long_rtf, 3),
            "pass_gate": pass_gate,
            "long_file_path": long_item.audio_path,
            "long_file_status": long_item.status_class,
        }
    return summary


def _winner(summary: dict[str, dict[str, Any]]) -> str | None:
    passing = [(name, payload) for name, payload in summary.items() if bool(payload.get("pass_gate"))]
    if not passing:
        return None
    passing.sort(
        key=lambda item: (
            float(item[1].get("avg_rtf_clean") or 0.0),
            float(item[1].get("avg_chars_per_min_clean") or 0.0),
        ),
        reverse=True,
    )
    return passing[0][0]


def _write_csv(path: Path, rows: list[RunResult]) -> None:
    if rows:
        fieldnames = [key for key in asdict(rows[0]).keys() if key != "transcript_text"]
    else:
        fieldnames = [field for field in RunResult.__dataclass_fields__ if field != "transcript_text"]  # type: ignore[attr-defined]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            payload = asdict(row)
            payload.pop("transcript_text", None)
            writer.writerow(payload)


def _snippet(text: str, part: str, width: int = 200) -> str:
    normalized = " ".join(text.split())
    if len(normalized) <= width:
        return normalized
    if part == "head":
        return normalized[:width]
    if part == "tail":
        return normalized[-width:]
    middle = len(normalized) // 2
    half = width // 2
    start = max(0, middle - half)
    end = min(len(normalized), start + width)
    return normalized[start:end]


def _write_report(
    *,
    path: Path,
    endpoint: str,
    profiles: list[str],
    runs: list[RunResult],
    summary: dict[str, dict[str, Any]],
    winner: str | None,
) -> None:
    timestamp = datetime.now(timezone.utc).isoformat()
    grouped: dict[str, list[RunResult]] = {}
    for run in runs:
        grouped.setdefault(run.profile, []).append(run)

    lines: list[str] = []
    lines.append("# Local STT Benchmark Report")
    lines.append("")
    lines.append(f"- Generated at (UTC): `{timestamp}`")
    lines.append(f"- Endpoint: `{endpoint}`")
    lines.append(f"- Profiles: `{', '.join(profiles)}`")
    lines.append("")
    lines.append("## Gate Summary")
    lines.append("")
    lines.append("| Profile | Issues (error+partial) | Long file RTF | Avg clean RTF | Avg clean chars/min | Pass gate |")
    lines.append("|---|---:|---:|---:|---:|---|")
    for profile in profiles:
        payload = summary.get(profile, {})
        lines.append(
            "| "
            f"{profile} | "
            f"{int(payload.get('issues_total') or 0)} | "
            f"{float(payload.get('long_file_rtf') or 0):.3f} | "
            f"{float(payload.get('avg_rtf_clean') or 0):.3f} | "
            f"{float(payload.get('avg_chars_per_min_clean') or 0):.3f} | "
            f"{'yes' if payload.get('pass_gate') else 'no'} |"
        )
    lines.append("")
    if winner:
        lines.append(f"Automatic winner by gate+speed proxy: `{winner}`.")
    else:
        lines.append("No profile passed the hard gate. Next step: config+code stage (quality retry for bad cases).")
    lines.append("")
    lines.append("## Manual Quality Fragments")
    lines.append("")
    lines.append("Use these snippets to compare names/numbers/meaning against baseline.")
    lines.append("")
    for profile in profiles:
        profile_rows = grouped.get(profile, [])
        if not profile_rows:
            continue
        long_row = max(profile_rows, key=lambda item: item.audio_seconds)
        lines.append(f"### {profile}")
        lines.append("")
        lines.append(f"- Long file: `{long_row.audio_path}`")
        lines.append(f"- Status: `{long_row.status_class}`")
        if long_row.status_class != "done":
            lines.append(f"- Error: `{long_row.error_detail or long_row.error_code or 'unknown'}`")
            lines.append("")
            continue
        lines.append(f"- Head: `{_snippet(long_row.transcript_text, 'head')}`")
        lines.append(f"- Middle: `{_snippet(long_row.transcript_text, 'middle')}`")
        lines.append(f"- Tail: `{_snippet(long_row.transcript_text, 'tail')}`")
        lines.append("")

    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def _resolve_audio_files(paths: list[str]) -> list[Path]:
    resolved: list[Path] = []
    for raw in paths:
        candidate = Path(raw)
        if not candidate.is_absolute():
            candidate = (_repo_root() / candidate).resolve()
        if not candidate.exists():
            raise RuntimeError(f"Audio file does not exist: {candidate}")
        resolved.append(candidate)
    return resolved


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark Nimble local STT profiles (P0..P4).")
    parser.add_argument("--endpoint", default="", help="Local STT endpoint, e.g. http://100.96.131.60:8088")
    parser.add_argument("--token", default="", help="Bearer token for local STT endpoint")
    parser.add_argument("--token-file", default="", help="Path to file containing local STT bearer token")
    parser.add_argument(
        "--profiles",
        nargs="+",
        default=["p0", "p1", "p2"],
        choices=["p0", "p1", "p2", "p3", "p4"],
        help="Profiles to benchmark",
    )
    parser.add_argument("--language", default="ru", help="Language query value for /v1/audio/transcriptions")
    parser.add_argument("--vad", default="true", choices=["true", "false"], help="VAD query value")
    parser.add_argument("--repeat-count", type=int, default=1, help="How many attempts per file/profile")
    parser.add_argument("--poll-sec", type=float, default=1.5, help="Polling interval for status endpoint")
    parser.add_argument("--job-timeout-sec", type=int, default=3600, help="Per-job timeout in seconds")
    parser.add_argument("--restart-wait-sec", type=int, default=180, help="Wait for /health after profile restart")
    parser.add_argument(
        "--audio",
        nargs="+",
        default=DEFAULT_AUDIO_FILES,
        help="Audio files to benchmark (absolute or repo-relative paths)",
    )
    parser.add_argument("--output-dir", default="output/stt_benchmark", help="Output directory root")

    parser.add_argument("--ssh-target", default="", help="SSH target for remote profile apply, e.g. root@100.96.131.60")
    parser.add_argument("--ssh-password", default="", help="SSH password (discouraged, prefer --ssh-password-file)")
    parser.add_argument("--ssh-password-file", default="", help="Path to file with SSH password")
    parser.add_argument("--remote-env-file", default="/etc/nimble-stt/nimble-stt.env", help="Remote env file path")
    parser.add_argument(
        "--remote-restart-cmd",
        default="systemctl restart nimble-stt-api.service nimble-stt-worker.service",
        help="Remote command used to restart STT services",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    endpoint = (args.endpoint or _default_endpoint()).rstrip("/")
    token: str | None = None
    if args.token:
        token = args.token.strip()
    elif args.token_file:
        token = Path(args.token_file).read_text(encoding="utf-8").strip() or None
    else:
        token = _default_token()

    if not token:
        print("warning: LOCAL_STT_TOKEN is empty; requests will be sent without Authorization header", file=sys.stderr)

    audio_files = _resolve_audio_files(args.audio)
    durations = {str(path): _ffprobe_duration_seconds(path) for path in audio_files}

    ssh_password = ""
    if args.ssh_target:
        ssh_password = args.ssh_password.strip()
        if not ssh_password and args.ssh_password_file:
            ssh_password = Path(args.ssh_password_file).read_text(encoding="utf-8").strip()
        if not ssh_password:
            raise RuntimeError("--ssh-target requires --ssh-password or --ssh-password-file")
        if "p0" not in args.profiles:
            raise RuntimeError("Profile list must include p0 when remote env mutation is enabled")
    elif any(profile != "p0" for profile in args.profiles):
        raise RuntimeError("Profiles p1/p2/p3/p4 require --ssh-target (remote profile switch + restart)")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    output_root = (_repo_root() / args.output_dir / stamp).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    remote_manager: RemoteProfileManager | None = None
    if args.ssh_target:
        remote_manager = RemoteProfileManager(
            ssh_target=args.ssh_target,
            ssh_password=ssh_password,
            remote_env_file=args.remote_env_file,
            remote_restart_cmd=args.remote_restart_cmd,
        )
        remote_manager.prepare()

    all_runs: list[RunResult] = []
    detailed_runs: list[dict[str, Any]] = []

    try:
        for profile in args.profiles:
            print(f"\n=== Profile {profile} ===", flush=True)
            if remote_manager:
                overrides = PROFILE_OVERRIDES.get(profile, {})
                remote_manager.apply_profile(profile, overrides)
                remote_manager.restart_services()
                _wait_for_health(endpoint, timeout_sec=args.restart_wait_sec)
                print("Remote profile applied and service restarted", flush=True)

            for attempt in range(1, max(1, args.repeat_count) + 1):
                for audio_path in audio_files:
                    print(f"[{profile}] attempt={attempt} file={audio_path.name}", flush=True)
                    base_result = _submit_and_wait(
                        endpoint=endpoint,
                        token=token,
                        audio_path=audio_path,
                        audio_seconds=durations[str(audio_path)],
                        language=args.language,
                        vad=(args.vad == "true"),
                        poll_sec=args.poll_sec,
                        timeout_sec=args.job_timeout_sec,
                    )
                    base_result.profile = profile
                    base_result.attempt = attempt
                    all_runs.append(base_result)

                    detailed_runs.append(
                        {
                            **asdict(base_result),
                            "snippet_head": _snippet(base_result.transcript_text, "head"),
                            "snippet_middle": _snippet(base_result.transcript_text, "middle"),
                            "snippet_tail": _snippet(base_result.transcript_text, "tail"),
                        }
                    )
                    rtf_str = f"{base_result.rtf:.2f}" if base_result.rtf is not None else "n/a"
                    print(
                        f"  -> status={base_result.status_class} rtf={rtf_str} "
                        f"chars={base_result.chars} err={base_result.error_code or '-'}",
                        flush=True,
                    )
    finally:
        if remote_manager:
            print("\nRestoring original remote STT profile...", flush=True)
            remote_manager.restore()
            _wait_for_health(endpoint, timeout_sec=args.restart_wait_sec)
            print("Remote profile restored", flush=True)

    summary = _aggregate(all_runs)
    winner = _winner(summary)

    results_json = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "endpoint": endpoint,
        "profiles": args.profiles,
        "audio_files": [str(path) for path in audio_files],
        "durations_seconds": durations,
        "summary": summary,
        "winner": winner,
        "manual_quality_required": True,
        "runs": detailed_runs,
    }

    json_path = output_root / "results.json"
    csv_path = output_root / "runs.csv"
    report_path = output_root / "report.md"

    json_path.write_text(json.dumps(results_json, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _write_csv(csv_path, all_runs)
    _write_report(
        path=report_path,
        endpoint=endpoint,
        profiles=args.profiles,
        runs=all_runs,
        summary=summary,
        winner=winner,
    )

    print("\nBenchmark completed.", flush=True)
    print(f"- JSON: {json_path}", flush=True)
    print(f"- CSV:  {csv_path}", flush=True)
    print(f"- MD:   {report_path}", flush=True)
    if winner:
        print(f"- Automatic winner (manual quality check still required): {winner}", flush=True)
    else:
        print("- No profile passed hard gate; proceed to config+code stage.", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
