import base64
import io
import re
from contextlib import contextmanager
from pathlib import Path
import pillow_avif  # Registers AVIF decoding with Pillow.
from PIL import Image
from .config import MAX_PROMPT_CHARS, OUTPUT_SIZE, SHOT_DESCRIPTIONS

@contextmanager
def api_image(path: Path):
    """Return a supported JPEG/PNG input stream without changing source files."""
    with Image.open(path) as image:
        normalized = image.convert("RGB")
        stream = io.BytesIO()
        fmt = "PNG" if path.suffix.lower() == ".png" else "JPEG"
        normalized.save(stream, format=fmt, **({"quality": 95} if fmt == "JPEG" else {}))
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

def save_generated_image(encoded: str, info: dict, output_dir: Path) -> Path:
    data = base64.b64decode(encoded)
    folder = output_dir / str(info["garment"])
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / info["filename"]
    partial = output.with_name(output.stem + ".partial.png")
    with Image.open(io.BytesIO(data)) as generated:
        generated.convert("RGB").resize(OUTPUT_SIZE, Image.Resampling.LANCZOS).save(partial, format="PNG", optimize=True)
    partial.replace(output)
    return output
