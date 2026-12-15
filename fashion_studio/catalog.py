from pathlib import Path
from .config import IMAGE_EXTS, GARMENTS_DIR, MODELS_DIR

def images_in(folder: Path) -> list[Path]:
    if not folder.exists():
        return []
    return sorted((p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS), key=lambda p: str(p).lower())

def numbered_sets(folder: Path) -> list[tuple[str, list[Path]]]:
    if not folder.exists():
        return []
    dirs = sorted((p for p in folder.iterdir() if p.is_dir() and p.name.isdigit()), key=lambda p: int(p.name))
    result = []
    for directory in dirs:
        photos = images_in(directory)
        if photos:
            result.append((directory.name, photos))
    return result

def garment_sets() -> list[tuple[str, list[Path]]]:
    return numbered_sets(GARMENTS_DIR)

def model_sets() -> list[tuple[str, list[Path]]]:
    return numbered_sets(MODELS_DIR)
