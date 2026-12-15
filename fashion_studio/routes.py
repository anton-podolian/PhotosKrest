import json
import os
import uuid
from typing import Literal
from urllib.parse import quote

from fastapi import APIRouter, FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .batches import current_client, find_remote_batch, launch_submit
from .catalog import garment_sets, model_sets
from .config import MODEL, MODELS_DIR, OUT_DIR, PROMPT_PATH, WEB_DIR
from .images import save_generated_image
from .state import STATE, STATE_LOCK, fresh_state, log, save_state_locked, state_snapshot, update

app = FastAPI(title="Modern Fashion Batch Studio", docs_url=None, redoc_url=None)
router = APIRouter()

class StartRequest(BaseModel):
    api_key: str | None = None
    model: Literal["gpt-image-2.5-sunburst"] = MODEL
    quality: Literal["low", "medium", "high"] = "medium"
    shots: Literal[1, 3] = 3
    start_model: int = Field(default=1, ge=1, le=50)
    selected_garments: list[str] = Field(default_factory=list)

@router.get("/")
def homepage():
    return FileResponse(WEB_DIR / "index.html")


@router.get("/api/catalog")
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


@router.get("/api/status")
def status():
    return state_snapshot()


@router.post("/api/selection")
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


@router.post("/api/start")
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


@router.post("/api/continue")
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


@router.post("/api/batch/check")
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


@router.post("/api/batch/download")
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
                        save_generated_image(image_data, info, OUT_DIR)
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


@router.post("/api/reset")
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


@router.get("/result2/{relative_path:path}")
def result_file(relative_path: str):
    candidate = (OUT_DIR / relative_path).resolve()
    try:
        candidate.relative_to(OUT_DIR.resolve())
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="Файл не найден.") from exc
    if not candidate.is_file() or candidate.suffix.lower() != ".png" or candidate.name.startswith("."):
        raise HTTPException(status_code=404, detail="Файл не найден.")
    return FileResponse(candidate, media_type="image/png")


app.include_router(router)
