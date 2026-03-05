# AI Transcription Server Deploy

Production-ready local STT deployment for NVIDIA GPU servers (tested on RTX 3060m) using:
- `faster-whisper`
- Redis + RQ queues (`short` / `mid` / `long`)
- FastAPI status API
- Systemd services

## Repository Structure
- `local_stt_service/` — STT API + worker implementation
- `systemd/` — service units and env template
- `scripts/benchmark_local_stt_profiles.py` — profile benchmark tool (speed/quality)

## 1) Install
```bash
sudo mkdir -p /opt/nimble-stt
sudo chown "$USER":"$USER" /opt/nimble-stt
cd /opt/nimble-stt

python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r local_stt_service/requirements.txt
```

## 2) Runtime Config
```bash
sudo mkdir -p /etc/nimble-stt
sudo cp systemd/nimble-stt.env.example /etc/nimble-stt/nimble-stt.env
sudo nano /etc/nimble-stt/nimble-stt.env
```

Recommended safe baseline for 6GB VRAM:
- `MODEL_NAME=turbo`
- `COMPUTE_TYPE=float16`
- `BATCHING_ENABLED=0`
- `BATCH_SIZE=2`
- `BEAM_SIZE=5`
- `TEMPERATURE=0.0`
- `OOM_RETRY_ENABLED=1`
- `QUALITY_RETRY_ENABLED=1`
- `QUALITY_RETRY_MAX_AUDIO_MINUTES=8`

## 3) Register Systemd Services
```bash
sudo cp systemd/nimble-stt-api.service /etc/systemd/system/
sudo cp systemd/nimble-stt-worker.service /etc/systemd/system/

sudo systemctl daemon-reload
sudo systemctl enable --now nimble-stt-api.service
sudo systemctl enable --now nimble-stt-worker.service

sudo systemctl status nimble-stt-api.service --no-pager
sudo systemctl status nimble-stt-worker.service --no-pager
```

## 4) Health Checks
```bash
curl -s http://127.0.0.1:8088/health
curl -s http://127.0.0.1:8088/ready
```

## 5) Benchmark Profiles
Use benchmark tool from this repo root:
```bash
python3 scripts/benchmark_local_stt_profiles.py \
  --endpoint http://<server-ip>:8088 \
  --token <stt-token> \
  --profiles p0 p1 p2 p3 p4 \
  --audio /path/a.wav /path/b.wav /path/c.wav
```

## Notes
- If another GPU service consumes VRAM, STT throughput/quality can degrade.
- OOM adaptive retry is enabled in code (`local_stt_service/tasks.py`) to keep jobs from hard-failing under pressure.
