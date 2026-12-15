from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
GARMENTS_DIR = ROOT / "A20 Machine"
MODELS_DIR = ROOT / "machine models"
PROMPT_PATH = ROOT / 'промпт сучасні.txt'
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
