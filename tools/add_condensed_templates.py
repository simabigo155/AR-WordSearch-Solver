"""Append templates of narrow (condensed) fonts, sharp and camera-blurred.

Run once, after make_templates.py:  python tools/add_condensed_templates.py
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ar_wordsearch.letters import normalize_glyph  # noqa: E402

# (file name, variation name for variable fonts)
FONTS = [("Oswald[wght].ttf", "Medium"), ("Oswald[wght].ttf", "SemiBold"),
         ("RobotoCondensed[wght].ttf", "Bold"),
         ("LiberationSansNarrow-Bold.ttf", None),
         ("DejaVuSansCondensed-Bold.ttf", None),
         ("ARIALNB.TTF", None), ("bahnschrift.ttf", "SemiBold Condensed")]
FOLDERS = [Path("/usr/share/fonts"), Path("C:/Windows/Fonts")]


def main():
    path = ROOT / "templates" / "templates.npz"
    data = dict(np.load(path, allow_pickle=True))
    images, extra = [], {k: [] for k in data if k != "images"}
    used = []
    for name, variation in FONTS:
        files = [f for d in FOLDERS if d.exists() for f in d.rglob("*")
                 if f.name == name]
        if not files or f"narrow:{name}:{variation}" in data["font_families"]:
            continue
        font = ImageFont.truetype(str(files[0]), 96)
        if variation:
            try:
                font.set_variation_by_name(variation)
            except OSError:
                continue
        used.append(name)
        for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            page = Image.new("L", (160, 160), 255)
            ImageDraw.Draw(page).text((80, 80), letter, font=font, fill=30,
                                      anchor="mm")
            sharp = np.array(page)
            for blur in (0, 1.0):
                cell = cv2.resize(sharp, (48, 48),
                                  interpolation=cv2.INTER_AREA)
                if blur:
                    cell = cv2.GaussianBlur(cell, (0, 0), blur)
                images.append(normalize_glyph(cell))
                values = {"labels": letter,
                          "font_families": f"narrow:{name}:{variation}",
                          "font_styles": "condensed", "font_sizes": 96,
                          "rotation_degrees": 0}
                for key in extra:
                    extra[key].append(values[key])
    if not images:
        print("Nothing to add.")
        return
    data["images"] = np.concatenate([data["images"], np.stack(images)])
    for key, items in extra.items():
        data[key] = np.concatenate([data[key], np.array(items)])
    np.savez_compressed(path, **data)
    print("Added", len(images), "templates from", used)


if __name__ == "__main__":
    main()
