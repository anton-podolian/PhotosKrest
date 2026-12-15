import json
import threading
from .config import MODEL, OUT_DIR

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
        state["phase"] = "submission_unknown" if state.get("phase") == "creating" else "interrupted"
        state["running"] = False
        state.setdefault("logs", []).append("Контейнер остановлен во время подготовки пакета. Продолжите отправку; уже загруженные референсы сохранены.")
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

def state_snapshot() -> dict:
    with STATE_LOCK:
        return dict(STATE, logs=list(STATE.get("logs", [])))
