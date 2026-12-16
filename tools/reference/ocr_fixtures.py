import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


root = Path(sys.argv[1])
font_path = sys.argv[2]
root.mkdir()
cases = [
    ("reference", (448, 160), "VEGA-56 / GFX900\nRévision 04", 34, "#202225", "#faf9f5"),
    ("receipt", (320, 224), "CODE 7316 / B2\nTOTAL 19,80 EUR\nDATE 2026-12-16", 25, "#181818", "#ffffff"),
    ("light-print", (480, 128), "LOT 7C9B  VERSION 02\nSÉRIE N° 1047", 25, "#7b7784", "#e7e5ea"),
]
for name, size, text, font_size, ink, paper in cases:
    image = Image.new("RGB", size, paper)
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(font_path, font_size)
    draw.multiline_text((20, 20), text, font=font, fill=ink, spacing=8)
    image.save(root / f"{name}.png")
(root / "expected.json").write_text(
    json.dumps({row[0]: row[2] for row in cases}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
)
