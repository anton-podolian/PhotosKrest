from __future__ import annotations

import base64
import io
import json
import os
import random
import re
import threading
import uuid
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Literal
from urllib.parse import quote

import pillow_avif  # noqa: F401 - registers AVIF decoding with Pillow
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from openai import OpenAI
from PIL import Image
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")
GARMENTS_DIR = ROOT / "A20 Machine"
MODELS_DIR = ROOT / "machine models"
PROMPT_PATH = ROOT / "промпт сучасні.txt"
OUT_DIR = ROOT / "result2"
OUT_DIR.mkdir(exist_ok=True)
WEB_DIR = ROOT / "web"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".avif"}
OUTPUT_SIZE = (1080, 1350)
API_SIZE = "1024x1280"
MAX_PROMPT_CHARS = 32_000
MODEL = "gpt-image-2.5-sunburst"
LOCATIONS = [
    ("DARK URBAN LUXURY", "dark modern urban architecture with refined stone and soft dramatic light"),
    ("LIGHT URBAN CHIC", "bright contemporary architecture, pale stone, warm daylight and elegant lines"),
    ("ARCHITECTURAL STUDIO", "textured designer studio with restrained architectural details and soft editorial light"),
    ("DESIGNER LUXURY INTERIOR", "quiet luxury interior with tasteful designer furniture and natural materials"),
]
SHOT_DESCRIPTIONS = {
    1: "Create the primary modern premium fashion image. Show a natural elegant full or three-quarter body pose with the embroidered garment clearly visible.",
    2: "Create a clean catalog photograph. Show the garment and its silhouette clearly on the model.",
    3: "Create a closer fashion photograph that clearly shows the exact embroidery, stitching, and fabric texture while keeping the model recognizable.",
}

STATE_LOCK = threading.RLock()
SESSION_FILE = OUT_DIR / "session.json"


def fresh_state() -> dict:
    return {
        "running": False, "phase": "idle", "progress": 0, "total": 0,
        "logs": [], "selected_garments": None, "shots": 3,
        "model": MODEL, "quality": "medium", "start_model": 1,
        "batch_id": None, "batch_status": None, "batch_output_file_id": None,
        "batch_error_file_id": None, "job_id": None, "manifest": {},
        "uploaded_images": {}, "current_garment": None, "error": None,
        "downloaded": False,
    }


def save_state_locked() -> None:
    temp = SESSION_FILE.with_suffix(".json.tmp")
    temp.write_text(json.dumps(STATE, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(SESSION_FILE)


def load_state() -> dict:
    state = fresh_state()
    try:
        state.update(json.loads(SESSION_FILE.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError, TypeError):
        pass
    if state.get("phase") in {"preparing", "creating"}:
        interrupted_phase = "submission_unknown" if state.get("phase") == "creating" else "interrupted"
        state["phase"] = interrupted_phase
        state["running"] = False
        state.setdefault("logs", []).append("Контейнер остановлен при подготовке пакета. Продолжите отправку; уже загруженные референсы сохранены.")
    state["running"] = False
    return state


STATE = load_state()


def log(message: str) -> None:
    with STATE_LOCK:
        STATE.setdefault("logs", []).append(message)
        STATE["logs"] = STATE["logs"][-250:]
        save_state_locked()


def update(**changes) -> None:
    with STATE_LOCK:
        STATE.update(changes)
        STATE["logs"] = STATE.get("logs", [])[-250:]
        save_state_locked()


app = FastAPI(title="Modern Fashion Batch Studio", docs_url=None, redoc_url=None)


def images_in(folder: Path) -> list[Path]:
    if not folder.exists():
        return []
    return sorted(
        (p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS),
        key=lambda p: str(p).lower(),
    )


def numbered_sets(folder: Path) -> list[tuple[str, list[Path]]]:
    if not folder.exists():
        return []
    dirs = sorted(
        (p for p in folder.iterdir() if p.is_dir() and p.name.isdigit()),
        key=lambda p: int(p.name),
    )
    return [(p.name, images_in(p)) for p in dirs if images_in(p)]


def garment_sets() -> list[tuple[str, list[Path]]]:
    return numbered_sets(GARMENTS_DIR)


def model_sets() -> list[tuple[str, list[Path]]]:
    return numbered_sets(MODELS_DIR)


@contextmanager
def api_image(path: Path):
    """Return a supported JPEG/PNG/WebP input stream without changing source files."""
    with Image.open(path) as image:
        normalized = image.convert("RGB")
        stream = io.BytesIO()
        fmt = "PNG" if path.suffix.lower() == ".png" else "JPEG"
        save_options = {"quality": 95} if fmt == "JPEG" else {}
        normalized.save(stream, format=fmt, **save_options)
    stream.seek(0)
    stream.name = f"{path.stem}.{fmt.lower() if fmt == 'JPEG' else 'png'}"
    try:
        yield stream
    finally:
        stream.close()


def compact_master_prompt(prompt: str) -> str:
    """Remove chat-only steps, collage instructions, and conflicting output-size rules."""
    # The source prompt describes a fourth collage and a different frame size;
    # this app sends one image per request and controls dimensions through API.
    prompt = re.sub(r"(?ms)^# 2\..*?(?=^# 3\.)", "", prompt)
    prompt = re.sub(
        r"(?mi)^Розмір: \*\*1080 × 1420 px\.\*\*$",
        "Фінальний розмір файла: 1080 × 1350 px.",
        prompt,
    )
    # This application runs unattended, so remove the interactive Q&A section.
    prompt = re.sub(r"(?ms)^# 4\..*?(?=^# 5\.)", "", prompt)
    # The app creates three independent frames, never a fourth collage.
    prompt = re.sub(r"(?ms)^## КАДР №4\b.*?(?=^# 20\.)", "", prompt)
    # The master prompt's later steps assume an interactive chat and prescribe
    # different dimensions. The API request supplies its own fixed output size.
    prompt = re.sub(r"(?ms)^# 20\..*\Z", "", prompt)
    return prompt.strip()


def build_prompt(base: str, garment: str, frame: int, shots: int, location: tuple[str, str]) -> str:
    prompt = (
        base.strip() + "\n\n"
        "AUTOMATED IMAGE EDIT. Use image 1 as the model identity and body reference. "
        "Use the remaining images as references of the exact real garment. Dress the model in that garment. "
        "Preserve the product faithfully: embroidery pattern, colors, placement, neckline, sleeves, fabric, cut, and construction. "
        "Keep the model recognizable and anatomically natural. Do not invent text, logos, embroidery, or extra clothing. "
        "Return one photorealistic standalone image, not a collage, with no text or watermark.\n"
        f"Product folder: {garment}. Use the selected session location {location[0]}: {location[1]}. "
        "Keep the same location, styling, and overall campaign look across this product's three images.\n"
        f"Image {frame} of {shots}: {SHOT_DESCRIPTIONS[frame]}"
    )
    if len(prompt) > MAX_PROMPT_CHARS:
        raise ValueError(f"Промпт превышает лимит API ({len(prompt)} из {MAX_PROMPT_CHARS} символов).")
    return prompt


def current_client(key: str | None = None) -> OpenAI:
    api_key = (key or os.getenv("OPENAI_API_KEY", "")).strip()
    if not api_key:
        raise ValueError("Добавьте OPENAI_API_KEY в .env или в поле API-ключа.")
    return OpenAI(api_key=api_key)


def file_cache_key(path: Path) -> str:
    stat = path.stat()
    return f"{path.resolve()}|{stat.st_size}|{stat.st_mtime_ns}"


def upload_reference(client: OpenAI, path: Path) -> str:
    cache_key = file_cache_key(path)
    with STATE_LOCK:
        known = STATE.setdefault("uploaded_images", {}).get(cache_key)
    if known:
        return known
    with api_image(path) as stream:
        uploaded = client.files.create(file=(stream.name, stream.read()), purpose="vision")
    with STATE_LOCK:
        STATE.setdefault("uploaded_images", {})[cache_key] = uploaded.id
        save_state_locked()
    return uploaded.id


def make_jobs(client: OpenAI, model: str, quality: str, shots: int,
              start_model: int, selected: list[str], job_id: str) -> tuple[list[dict], dict]:
    garments = [(n, photos) for n, photos in garment_sets() if n in selected]
    models = model_sets()
    if not garments:
        raise ValueError(f"В A20 Machine/{GARMENTS_DIR} не найдено фото в выбранных номерных папках.")
    if not models:
        raise ValueError(f"В machine models/{MODELS_DIR} не найдено фото в номерных папках.")
    if not PROMPT_PATH.exists():
        raise ValueError(f"Не найден новый промпт: {PROMPT_PATH}")
    raw_prompt = PROMPT_PATH.read_text(encoding="utf-8-sig")
    base_prompt = compact_master_prompt(raw_prompt)
    if len(base_prompt) > MAX_PROMPT_CHARS:
        raise ValueError(f"Основной промпт после очистки длиннее лимита API ({len(base_prompt)} символов).")
    log(f"Новый промпт загружен: {len(raw_prompt)} → {len(base_prompt)} символов.")
    locations = {}
    try:
        locations = json.loads((OUT_DIR / "background_choices.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        pass

    records: list[dict] = []
    manifest: dict[str, dict] = {}
    for garment_index, (garment, garment_photos) in enumerate(garments):
        model_number, model_photos = models[(start_model + garment_index) % len(models)]
        model_photo = model_photos[garment_index % len(model_photos)]
        if garment not in locations:
            locations[garment] = list(random.choice(LOCATIONS))
            temp = OUT_DIR / "background_choices.json.tmp"
            temp.write_text(json.dumps(locations, ensure_ascii=False, indent=2), encoding="utf-8")
            temp.replace(OUT_DIR / "background_choices.json")
        location = tuple(locations[garment])
        log(f"Изделие {garment}: модель {model_number}, локация {location[0]}.")
        if 1 + len(garment_photos) > 16:
            raise ValueError(f"В папке {garment} слишком много референсов: API допускает максимум 16 изображений вместе с моделью.")
        image_ids = [upload_reference(client, model_photo)]
        image_ids.extend(upload_reference(client, photo) for photo in garment_photos)
        for frame in range(1, shots + 1):
            custom_id = f"{job_id}-{garment}-{frame}"
            output_name = f"модель{model_number}_изделие{garment}_кадр{frame}.png"
            body = {
                "model": model, "images": [{"file_id": image_id} for image_id in image_ids],
                "prompt": build_prompt(base_prompt, garment, frame, shots, location),
                "quality": quality, "size": API_SIZE, "output_format": "png",
            }
            records.append({"custom_id": custom_id, "method": "POST", "url": "/v1/images/edits", "body": body})
            manifest[custom_id] = {"garment": garment, "model": model_number, "frame": frame, "filename": output_name}
    input_path = OUT_DIR / f".batch-input-{job_id}.jsonl"
    with input_path.open("w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
    if input_path.stat().st_size > 200 * 1024 * 1024:
        raise ValueError("JSONL пакет превысил лимит Batch в 200 MB.")
    update(total=len(records), manifest=manifest)
    return records, manifest


def find_remote_batch(client: OpenAI, job_id: str):
    # Recover the narrow case where OpenAI accepted a create request just before
    # the container stopped and the batch ID was not checkpointed locally.
    page = client.batches.list(limit=100)
    while True:
        for item in page.data:
            metadata = getattr(item, "metadata", None) or {}
            if metadata.get("local_job_id") == job_id:
                return item
        if not getattr(page, "has_more", False) or not page.data:
            break
        page = client.batches.list(limit=100, after=page.data[-1].id)
    return None


def submit_job(api_key: str, retry_uncertain: bool = False) -> None:
    try:
        client = current_client(api_key)
        with STATE_LOCK:
            model = STATE["model"]
            quality = STATE["quality"]
            shots = STATE["shots"]
            start_model = STATE["start_model"] - 1
            selected = list(STATE["selected_garments"] or [])
            job_id = STATE["job_id"]
        if not job_id:
            job_id = uuid.uuid4().hex
            update(job_id=job_id)
        if retry_uncertain:
            existing = find_remote_batch(client, job_id)
            if existing:
                update(batch_id=existing.id, batch_status=existing.status, phase="submitted", running=False)
                log(f"Найден ранее отправленный Batch: {existing.id} ({existing.status}).")
                return
        _, _ = make_jobs(client, model, quality, shots, start_model, selected, job_id)
        input_path = OUT_DIR / f".batch-input-{job_id}.jsonl"
        with input_path.open("rb") as stream:
            input_file = client.files.create(file=(input_path.name, stream.read()), purpose="batch")
        log(f"JSONL пакет загружен в OpenAI ({input_file.id}); создаю Batch.")
        update(phase="creating", running=True)
        batch = client.batches.create(
            input_file_id=input_file.id,
            endpoint="/v1/images/edits",
            completion_window="24h",
            metadata={"local_job_id": job_id},
            output_expires_after={"anchor": "created_at", "seconds": 2592000},
        )
        update(
            phase="submitted", running=False, batch_id=batch.id, batch_status=batch.status,
            batch_output_file_id=getattr(batch, "output_file_id", None),
            batch_error_file_id=getattr(batch, "error_file_id", None), error=None,
        )
        log(f"Batch отправлен: {batch.id}. OpenAI может обрабатывать его до 24 часов.")
    except Exception as exc:
        message = str(exc).replace(api_key, "[скрытый API-ключ]")
        update(phase="submission_unknown" if not retry_uncertain else "failed", running=False, error=message)
        log(f"Не удалось подтвердить отправку пакета: {message}")


def launch_submit(key: str, retry_uncertain: bool = False) -> None:
    threading.Thread(target=submit_job, args=(key, retry_uncertain), daemon=True).start()


def state_snapshot() -> dict:
    with STATE_LOCK:
        return dict(STATE, logs=list(STATE.get("logs", [])))


class StartRequest(BaseModel):
    api_key: str | None = None
    model: Literal["gpt-image-2.5-sunburst"] = MODEL
    quality: Literal["low", "medium", "high"] = "medium"
    shots: Literal[1, 3] = 3
    start_model: int = Field(default=1, ge=1, le=50)
    selected_garments: list[str] = Field(default_factory=list)


@app.get("/")
def homepage():
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/catalog")
def catalog():
    garments = garment_sets()
    models = model_sets()
    with STATE_LOCK:
        selected = STATE.get("selected_garments")
    outputs = [
        {"label": f"Изделие {p.parent.name} · {p.name}",
         "url": "/result2/" + quote(p.relative_to(OUT_DIR).as_posix(), safe="/")}
        for p in sorted(OUT_DIR.rglob("*.png"), key=lambda p: str(p).lower())
        if not p.name.endswith(".partial.png") and not p.name.startswith(".")
    ]
    return {
        "garments": [{"number": n, "photos": len(photos), "selected": selected is None or n in selected} for n, photos in garments],
        "models": [{"number": n, "photos": len(photos)} for n, photos in models],
        "prompt_found": PROMPT_PATH.exists(), "prompt_name": PROMPT_PATH.name,
        "output_size": "1080 × 1350 px", "outputs": outputs,
    }


@app.get("/api/status")
def status():
    return state_snapshot()


@app.post("/api/selection")
def save_selection(request: StartRequest):
    with STATE_LOCK:
        if STATE["running"] or STATE["phase"] != "idle":
            raise HTTPException(status_code=409, detail="Сначала завершите или сбросьте текущую сессию.")
        available = {number for number, _ in garment_sets()}
        invalid = set(request.selected_garments) - available
        if invalid:
            raise HTTPException(status_code=400, detail="Неизвестные папки: " + ", ".join(sorted(invalid)))
        STATE["selected_garments"] = request.selected_garments
        save_state_locked()
    return {"saved": True}


@app.post("/api/start")
def start(request: StartRequest):
    try:
        current_client(request.api_key)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    available = {number for number, _ in garment_sets()}
    selected = list(dict.fromkeys(request.selected_garments))
    if not selected:
        raise HTTPException(status_code=400, detail="Отметьте хотя бы одно изделие.")
    invalid = set(selected) - available
    if invalid:
        raise HTTPException(status_code=400, detail="Нет фото в папках: " + ", ".join(sorted(invalid)))
    if not model_sets():
        raise HTTPException(status_code=400, detail=f"В {MODELS_DIR} нет фото в номерных папках.")
    with STATE_LOCK:
        if STATE["running"] or STATE["phase"] != "idle":
            raise HTTPException(status_code=409, detail="Есть сохранённая Batch-сессия. Проверьте её или сбросьте перед новой.")
        STATE.update(
            running=True, phase="preparing", progress=0,
            total=len(selected) * request.shots, logs=[], selected_garments=selected,
            shots=request.shots, model=request.model, quality=request.quality,
            start_model=request.start_model, job_id=uuid.uuid4().hex,
            batch_id=None, batch_status=None, batch_output_file_id=None,
            batch_error_file_id=None, manifest={}, error=None, downloaded=False,
        )
        save_state_locked()
    launch_submit((request.api_key or os.getenv("OPENAI_API_KEY", "")).strip())
    return {"started": True}


@app.post("/api/continue")
def continue_submission(request: StartRequest):
    key = (request.api_key or os.getenv("OPENAI_API_KEY", "")).strip()
    try:
        current_client(key)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    with STATE_LOCK:
        if STATE["running"]:
            raise HTTPException(status_code=409, detail="Пакет уже готовится.")
        if STATE["phase"] not in {"interrupted", "submission_unknown", "failed"} or STATE.get("batch_id"):
            raise HTTPException(status_code=409, detail="Нет прерванной отправки для продолжения.")
        STATE.update(running=True, phase="preparing", error=None)
        save_state_locked()
    launch_submit(key, retry_uncertain=True)
    return {"continued": True}


@app.post("/api/batch/check")
def check_batch(request: StartRequest):
    try:
        client = current_client(request.api_key)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    snapshot = state_snapshot()
    if snapshot.get("phase") in {"submission_unknown", "interrupted"} and not snapshot.get("batch_id"):
        try:
            batch = find_remote_batch(client, snapshot.get("job_id") or "")
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Не удалось проверить отправку: {exc}") from exc
        if batch:
            update(phase="submitted", batch_id=batch.id, batch_status=batch.status,
                   batch_output_file_id=getattr(batch, "output_file_id", None),
                   batch_error_file_id=getattr(batch, "error_file_id", None), error=None)
            log(f"Найден Batch {batch.id}: {batch.status}.")
        else:
            return {"found": False, "phase": snapshot["phase"], "message": "Batch пока не найден. Продолжить отправку можно кнопкой ниже."}
    else:
        if not snapshot.get("batch_id"):
            raise HTTPException(status_code=409, detail="В этой сессии ещё нет ID Batch.")
        try:
            batch = client.batches.retrieve(snapshot["batch_id"])
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Не удалось проверить Batch: {exc}") from exc
        counts = getattr(batch, "request_counts", None)
        completed_count = getattr(counts, "completed", snapshot.get("progress", 0))
        update(
            batch_status=batch.status,
            batch_output_file_id=getattr(batch, "output_file_id", None),
            batch_error_file_id=getattr(batch, "error_file_id", None),
            progress=completed_count,
        )
        log(f"Статус Batch обновлён: {batch.status}.")
    return state_snapshot()


def save_generated_image(encoded: str, info: dict) -> Path:
    data = base64.b64decode(encoded)
    folder = OUT_DIR / str(info["garment"])
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / info["filename"]
    partial = output.with_name(output.stem + ".partial.png")
    with Image.open(io.BytesIO(data)) as generated:
        final = generated.convert("RGB").resize(OUTPUT_SIZE, Image.Resampling.LANCZOS)
        final.save(partial, format="PNG", optimize=True)
    partial.replace(output)
    return output


@app.post("/api/batch/download")
def download_batch(request: StartRequest):
    try:
        client = current_client(request.api_key)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    snapshot = state_snapshot()
    if not snapshot.get("batch_id"):
        raise HTTPException(status_code=409, detail="Для сессии не сохранён Batch ID.")
    if snapshot.get("batch_status") not in {"completed", "failed", "expired", "cancelled"}:
        raise HTTPException(status_code=409, detail="Batch ещё выполняется. Сначала проверьте его статус.")
    output_id = snapshot.get("batch_output_file_id")
    error_id = snapshot.get("batch_error_file_id")
    if not output_id and not error_id:
        raise HTTPException(status_code=409, detail="У Batch нет доступных файлов результата или ошибки.")
    raw_path = OUT_DIR / f".batch-output-{snapshot['job_id']}.jsonl"
    manifest = snapshot.get("manifest", {})
    succeeded = 0
    failures: list[str] = []
    try:
        if output_id:
            try:
                client.files.content(output_id).write_to_file(str(raw_path))
            except Exception as exc:
                raise HTTPException(status_code=502, detail=f"Не удалось скачать файл Batch: {exc}") from exc
            with raw_path.open("r", encoding="utf-8") as stream:
                for line in stream:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    custom_id = row.get("custom_id", "")
                    info = manifest.get(custom_id)
                    response = row.get("response") or {}
                    body = response.get("body") or {}
                    image_data = ((body.get("data") or [{}])[0]).get("b64_json")
                    if info and response.get("status_code") == 200 and image_data:
                        save_generated_image(image_data, info)
                        succeeded += 1
                    else:
                        detail = row.get("error") or body.get("error") or f"HTTP {response.get('status_code', 'unknown')}"
                        failures.append(f"{custom_id}: {detail}")
    except Exception as exc:
        if isinstance(exc, HTTPException):
            raise
        update(error=f"Ошибка при разборе файла Batch: {exc}")
        raise HTTPException(status_code=500, detail=f"Не удалось обработать файл результатов: {exc}") from exc
    finally:
        try:
            raw_path.unlink()
        except OSError:
            pass
    if error_id:
        try:
            client.files.content(error_id).write_to_file(str(OUT_DIR / "batch_errors.jsonl"))
        except Exception as exc:
            failures.append(f"Файл ошибок Batch не удалось сохранить: {exc}")
    if not output_id and error_id:
        failures.append("OpenAI не предоставил файл изображений; сохранён batch_errors.jsonl.")
    update(phase="downloaded" if not failures else "partial", downloaded=True,
           progress=succeeded, error=None if not failures else f"Успешно: {succeeded}; ошибок: {len(failures)}")
    if failures:
        (OUT_DIR / "download_errors.txt").write_text("\n".join(failures), encoding="utf-8")
        log(f"Скачано {succeeded} изображений; ошибок: {len(failures)}. Список: download_errors.txt")
    else:
        log(f"Скачано {succeeded} изображений в result2; PNG 1080 × 1350 px.")
        return {"downloaded": succeeded, "failed": len(failures), "folder": "result2"}


@app.post("/api/reset")
def reset_session():
    with STATE_LOCK:
        if STATE["running"]:
            raise HTTPException(status_code=409, detail="Подготовка пакета ещё идёт.")
        if STATE.get("batch_id") and STATE.get("batch_status") not in {"completed", "failed", "expired", "cancelled"}:
            raise HTTPException(status_code=409, detail="Batch ещё выполняется в OpenAI. Сброс заблокирован, чтобы не потерять ссылку на его результаты.")
        STATE.clear()
        STATE.update(fresh_state())
        save_state_locked()
    return {"reset": True, "outputs_kept": True}


@app.get("/result2/{relative_path:path}")
def result_file(relative_path: str):
    candidate = (OUT_DIR / relative_path).resolve()
    try:
        candidate.relative_to(OUT_DIR.resolve())
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="Файл не найден.") from exc
    if not candidate.is_file() or candidate.suffix.lower() != ".png" or candidate.name.startswith("."):
        raise HTTPException(status_code=404, detail="Файл не найден.")
    return FileResponse(candidate, media_type="image/png")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
