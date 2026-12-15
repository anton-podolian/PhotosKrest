import json
import os
import random
import uuid
from pathlib import Path
from openai import OpenAI
from .catalog import garment_sets, model_sets
from .config import API_SIZE, LOCATIONS, MAX_PROMPT_CHARS, OUT_DIR, PROMPT_PATH
from .images import api_image, build_prompt
from .state import STATE, STATE_LOCK, log, save_state_locked, update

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

def make_jobs(client: OpenAI, model: str, quality: str, shots: int, start_model: int, selected: list[str], job_id: str) -> tuple[list[dict], dict]:
    garments = [(n, photos) for n, photos in garment_sets() if n in selected]
    models = model_sets()
    if not garments:
        raise ValueError(f"No photos found in selected numbered folders under {OUT_DIR.parent / 'A20 Machine'}.")
    if not models:
        raise ValueError(f"No photos found in numbered folders under {OUT_DIR.parent / 'machine models'}.")
    if not PROMPT_PATH.exists():
        raise ValueError(f"Master prompt not found: {PROMPT_PATH}")
    raw_prompt = PROMPT_PATH.read_text(encoding="utf-8-sig")
    from .images import compact_master_prompt
    base_prompt = compact_master_prompt(raw_prompt)
    if len(base_prompt) > MAX_PROMPT_CHARS:
        raise ValueError(f"Master prompt exceeds API limit ({len(base_prompt)} characters).")
    log(f"Loaded master prompt: {len(raw_prompt)} → {len(base_prompt)} characters.")
    try:
        locations = json.loads((OUT_DIR / "background_choices.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        locations = {}
    records, manifest = [], {}
    for index, (garment, garment_photos) in enumerate(garments):
        model_number, model_photos = models[(start_model + index) % len(models)]
        model_photo = model_photos[index % len(model_photos)]
        if garment not in locations:
            locations[garment] = list(random.choice(LOCATIONS))
            target = OUT_DIR / "background_choices.json"
            temp = target.with_suffix(".json.tmp")
            temp.write_text(json.dumps(locations, ensure_ascii=False, indent=2), encoding="utf-8")
            temp.replace(target)
        location = tuple(locations[garment])
        log(f"Garment {garment}: model {model_number}, location {location[0]}.")
        if 1 + len(garment_photos) > 16:
            raise ValueError(f"Too many reference images in folder {garment}; the API allows 16 images including the model.")
        image_ids = [upload_reference(client, model_photo)]
        image_ids.extend(upload_reference(client, photo) for photo in garment_photos)
        for frame in range(1, shots + 1):
            custom_id = f"{job_id}-{garment}-{frame}"
            filename = f"model{model_number}_garment{garment}_frame{frame}.png"
            body = {"model": model, "images": [{"file_id": image_id} for image_id in image_ids],
                    "prompt": build_prompt(base_prompt, garment, frame, shots, location),
                    "quality": quality, "size": API_SIZE, "output_format": "png"}
            records.append({"custom_id": custom_id, "method": "POST", "url": "/v1/images/edits", "body": body})
            manifest[custom_id] = {"garment": garment, "model": model_number, "frame": frame, "filename": filename}
    input_path = OUT_DIR / f".batch-input-{job_id}.jsonl"
    with input_path.open("w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
    if input_path.stat().st_size > 200 * 1024 * 1024:
        raise ValueError("Batch JSONL input exceeds the 200 MB limit.")
    update(total=len(records), manifest=manifest)
    return records, manifest

def find_remote_batch(client: OpenAI, job_id: str):
    page = client.batches.list(limit=100)
    while True:
        for item in page.data:
            if (getattr(item, "metadata", None) or {}).get("local_job_id") == job_id:
                return item
        if not getattr(page, "has_more", False) or not page.data:
            return None
        page = client.batches.list(limit=100, after=page.data[-1].id)

def submit_job(api_key: str, retry_uncertain: bool = False) -> None:
    try:
        client = current_client(api_key)
        with STATE_LOCK:
            model, quality, shots = STATE["model"], STATE["quality"], STATE["shots"]
            start_model, selected, job_id = STATE["start_model"] - 1, list(STATE["selected_garments"] or []), STATE["job_id"]
        if not job_id:
            job_id = uuid.uuid4().hex
            update(job_id=job_id)
        if retry_uncertain:
            existing = find_remote_batch(client, job_id)
            if existing:
                update(batch_id=existing.id, batch_status=existing.status, phase="submitted", running=False)
                log(f"Found previously submitted Batch: {existing.id} ({existing.status}).")
                return
        make_jobs(client, model, quality, shots, start_model, selected, job_id)
        input_path = OUT_DIR / f".batch-input-{job_id}.jsonl"
        with input_path.open("rb") as stream:
            input_file = client.files.create(file=(input_path.name, stream.read()), purpose="batch")
        log(f"Uploaded JSONL input ({input_file.id}); creating Batch.")
        update(phase="creating", running=True)
        batch = client.batches.create(input_file_id=input_file.id, endpoint="/v1/images/edits", completion_window="24h",
            metadata={"local_job_id": job_id}, output_expires_after={"anchor": "created_at", "seconds": 2592000})
        update(phase="submitted", running=False, batch_id=batch.id, batch_status=batch.status,
            batch_output_file_id=getattr(batch, "output_file_id", None), batch_error_file_id=getattr(batch, "error_file_id", None), error=None)
        log(f"Batch submitted: {batch.id}.")
    except Exception as exc:
        message = str(exc).replace(api_key, "[redacted API key]")
        update(phase="submission_unknown" if not retry_uncertain else "failed", running=False, error=message)
        log(f"Could not confirm batch submission: {message}")

def launch_submit(key: str, retry_uncertain: bool = False) -> None:
    import threading
    threading.Thread(target=submit_job, args=(key, retry_uncertain), daemon=True).start()
