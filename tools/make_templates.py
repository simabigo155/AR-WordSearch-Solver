
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import os
import re
import string
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ar_wordsearch.letters import normalize_glyph


TEMPLATES_DIR = PROJECT_ROOT / "templates"
OUTPUT_FILE = TEMPLATES_DIR / "templates.npz"

LETTERS = list(string.ascii_uppercase)

FONT_SIZES = (72,)
ROTATION_AUGMENTATIONS = (-2.0, 0.0, 2.0)
RENDER_SIZE = 120

MAX_FONT_FAMILIES = 12
MAX_STYLES_PER_FAMILY = 2


# Preferred font families when installed.
# Other suitable fonts are discovered automatically afterward.
PREFERRED_FAMILIES = [
    "Arial",
    "Calibri",
    "Georgia",
    "Verdana",
    "Tahoma",
    "Trebuchet MS",
    "Times New Roman",
    "Cambria",
    "Segoe UI",
    "Candara",
    "Consolas",
    "Courier New",
    "Comic Sans MS",
    "Century Gothic",
    "Liberation Sans",
    "Liberation Serif",
    "DejaVu Sans",
    "DejaVu Serif",
    "Lato",
    "Roboto",
    "Open Sans",
    "Inter",
    "Ubuntu",
    "Fira Sans",
    "Noto Sans",
    "Noto Serif",
]

FONT_EXTENSIONS = {".ttf", ".otf", ".ttc"}

EXCLUDED_FAMILY_TERMS = (
    "symbol", "wingding", "webding", "dingbat", "emoji", "icon",
    "ar pl", "amiri quran", "math", "arabic", "hebrew",
    "devanagari", "bengali", "gurmukhi", "gujarati", "tamil",
    "telugu", "thai", "khmer", "lao", "myanmar", "sinhala",
    "ethiopic", "armenian", "georgian", "cherokee", "cjk",
    "hangul", "kana", "braille", "pictograph", "segoe mdl2",
    "marlett",
)

ITALIC_STYLE_TERMS = (
    "italic", "oblique", "slanted", "kursiv"
)

BOLD_STYLE_TERMS = (
    "bold", "semibold", "demi", "heavy", "black"
)

REGULAR_STYLE_TERMS = (
    "regular", "normal", "book", "roman"
)


@dataclass(frozen=True)
class FontFace:
    family: str
    style: str
    path: Path
    face_index: int = 0


# -----------------------------------------------------------------------------
# Font discovery
# -----------------------------------------------------------------------------


def _font_directories() -> list[Path]:
    """Return likely system font directories across Windows, macOS and Linux."""

    candidates = []

    windir = Path(os.environ.get("WINDIR", "C:/Windows"))

    local_app_data = Path(
        os.environ.get(
            "LOCALAPPDATA",
            str(Path.home() / "AppData/Local")
        )
    )

    candidates.extend([
        windir / "Fonts",
        local_app_data / "Microsoft/Windows/Fonts",
        Path.home() / "Library/Fonts",
        Path("/System/Library/Fonts"),
        Path("/Library/Fonts"),
        Path("/usr/share/fonts/truetype"),
        Path("/usr/share/fonts/opentype"),
        Path("/usr/local/share/fonts"),
        Path.home() / ".fonts",
        Path.home() / ".local/share/fonts",
    ])

    found = []
    seen = set()

    for directory in candidates:
        try:
            resolved = directory.resolve()
        except OSError:
            continue

        if resolved.is_dir() and resolved not in seen:
            found.append(resolved)
            seen.add(resolved)

    return found


def _style_priority(style: str) -> tuple[int, str]:
    """Prefer regular faces, then bold faces, then other non-italic styles."""

    lowered = style.casefold()

    if any(term in lowered for term in ITALIC_STYLE_TERMS):
        return 99, lowered

    if any(term in lowered for term in REGULAR_STYLE_TERMS):
        return 0, lowered

    if any(term in lowered for term in BOLD_STYLE_TERMS):
        return 1, lowered

    return 2, lowered


def _is_usable_face(
    path: Path,
    face_index: int = 0,
) -> FontFace | None:
    """Load a font face and verify that it contains usable Latin capitals."""

    try:
        font = ImageFont.truetype(
            str(path),
            FONT_SIZES[0],
            index=face_index,
        )

        family, style = font.getname()

    except Exception:
        return None

    family = (family or path.stem).strip()
    style = (style or "Regular").strip()

    family_key = family.casefold()

    if not family:
        return None

    if any(
        term in family_key
        for term in EXCLUDED_FAMILY_TERMS
    ):
        return None

    if any(
        term in style.casefold()
        for term in ITALIC_STYLE_TERMS
    ):
        return None

    # Reject fonts with missing or repeated uppercase glyphs.
    signatures = set()
    valid = 0

    try:
        for letter in LETTERS:
            bbox = font.getbbox(letter)

            if (
                bbox is None
                or bbox[2] <= bbox[0]
                or bbox[3] <= bbox[1]
            ):
                continue

            mask = font.getmask(letter)
            signatures.add(hash(bytes(mask)))
            valid += 1

    except Exception:
        return None

    if valid < 25 or len(signatures) < 20:
        return None

    return FontFace(
        family=family,
        style=style,
        path=path,
        face_index=face_index,
    )


def discover_font_faces() -> list[FontFace]:
    """Discover installed Latin text fonts and select regular/bold faces."""

    grouped: dict[str, list[FontFace]] = defaultdict(list)

    visited_paths = set()

    for directory in _font_directories():

        try:
            paths = sorted(
                path
                for path in directory.rglob("*")
                if (
                    path.is_file()
                    and path.suffix.casefold() in FONT_EXTENSIONS
                )
            )

        except OSError:
            continue

        for path in paths:

            try:
                resolved = path.resolve()
            except OSError:
                continue

            if resolved in visited_paths:
                continue

            visited_paths.add(resolved)

            face = _is_usable_face(resolved)

            if face is not None:
                grouped[face.family.casefold()].append(face)

    preferred_lookup = {
        name.casefold(): index
        for index, name in enumerate(PREFERRED_FAMILIES)
    }

    selected_families = sorted(
        grouped,
        key=lambda key: (
            preferred_lookup.get(
                key,
                len(PREFERRED_FAMILIES)
            ),
            key,
        ),
    )[:MAX_FONT_FAMILIES]

    selected_faces = []

    for family_key in selected_families:

        faces = grouped[family_key]

        # Prefer regular and bold styles when available.
        faces = sorted(
            faces,
            key=lambda face: _style_priority(face.style),
        )

        unique = []
        seen_style = set()

        for face in faces:

            style_key = face.style.casefold()

            if style_key in seen_style:
                continue

            seen_style.add(style_key)
            unique.append(face)

        selected_faces.extend(
            unique[:MAX_STYLES_PER_FAMILY]
        )

    if not selected_faces:
        raise RuntimeError(
            "No suitable Latin text fonts were found. "
            "Check the system Fonts folder."
        )

    return selected_faces


# -----------------------------------------------------------------------------
# Letter rendering and augmentation
# -----------------------------------------------------------------------------


def render_letter(
    letter: str,
    font: ImageFont.FreeTypeFont,
) -> np.ndarray:
    """Render one uppercase English letter on a white square canvas."""

    image = Image.new(
        "L",
        (RENDER_SIZE, RENDER_SIZE),
        color=255,
    )

    draw = ImageDraw.Draw(image)

    bbox = draw.textbbox(
        (0, 0),
        letter,
        font=font,
    )

    left, top, right, bottom = bbox

    text_width = right - left
    text_height = bottom - top

    if text_width <= 0 or text_height <= 0:
        raise ValueError(
            f"Could not render letter: {letter}"
        )

    x = (
        (RENDER_SIZE - text_width) // 2
        - left
    )

    y = (
        (RENDER_SIZE - text_height) // 2
        - top
    )

    draw.text(
        (x, y),
        letter,
        fill=0,
        font=font,
    )

    return np.asarray(
        image,
        dtype=np.uint8,
    )


def _rotate_template(
    image: np.ndarray,
    angle: float,
) -> np.ndarray:
    """Apply a small rotation while preserving the 64x64 canvas."""

    if abs(angle) < 1e-8:
        return image.copy()

    matrix = cv2.getRotationMatrix2D(
        (32, 32),
        angle,
        1.0,
    )

    return cv2.warpAffine(
        image,
        matrix,
        (64, 64),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def _safe_name(value: str) -> str:
    """Convert a font family/style name to a safe folder/file name."""

    cleaned = re.sub(
        r"[^A-Za-z0-9._-]+",
        "_",
        value.strip(),
    )

    return cleaned.strip("._-") or "Font"


def _clear_generated_letter_pngs(folder: Path) -> None:
    """Remove old letter PNGs in a generated font-template folder."""

    if not folder.exists():
        return

    for path in folder.glob("*.png"):

        if path.stem and path.stem[0].upper() in LETTERS:

            try:
                path.unlink()

            except OSError as exc:
                raise OSError(
                    f"Could not replace old template {path}: {exc}"
                )


# -----------------------------------------------------------------------------
# Template generation
# -----------------------------------------------------------------------------


def generate_templates():
    """Create multi-family, multi-style templates plus small rotation variants.

    Each family is kept separate for leave-one-font-family-out evaluation.
    NPZ metadata records the family/style/size/rotation for every template.
    """

    faces = discover_font_faces()

    families = sorted({
        face.family
        for face in faces
    })

    print("Discovered installed Latin font faces:")

    for face in faces:
        print(
            f"  {face.family} / {face.style}: {face.path.name}"
        )

    all_images = []
    all_labels = []
    all_families = []
    all_styles = []
    all_sizes = []
    all_rotations = []

    legacy_base_saved = set()

    for face in faces:

        family_folder = (
            TEMPLATES_DIR / _safe_name(face.family)
        )

        family_folder.mkdir(
            parents=True,
            exist_ok=True,
        )

        family_key = face.family.casefold()

        if family_key not in legacy_base_saved:
            _clear_generated_letter_pngs(family_folder)

        print(
            f"\nGenerating: {face.family} / {face.style}"
        )

        for font_size in FONT_SIZES:

            font = ImageFont.truetype(
                str(face.path),
                font_size,
                index=face.face_index,
            )

            for letter in LETTERS:

                rendered = render_letter(
                    letter,
                    font,
                )

                normalized = normalize_glyph(rendered)

                if normalized.shape != (64, 64):
                    raise ValueError(
                        f"Invalid normalized shape for "
                        f"{face.family} {letter}: {normalized.shape}"
                    )

                style_token = _safe_name(face.style)

                for angle in ROTATION_AUGMENTATIONS:

                    variant = _rotate_template(
                        normalized,
                        angle,
                    )

                    all_images.append(variant)
                    all_labels.append(letter)
                    all_families.append(face.family)
                    all_styles.append(face.style)
                    all_sizes.append(font_size)
                    all_rotations.append(angle)

                    angle_token = (
                        "r0"
                        if abs(angle) < 1e-8
                        else f"r{'p' if angle > 0 else 'm'}{abs(int(angle))}"
                    )

                    filename = (
                        f"{letter}__{style_token}__"
                        f"{font_size}__{angle_token}.png"
                    )

                    Image.fromarray(variant).save(
                        family_folder / filename
                    )

                    # Preserve A.png ... Z.png as the first base face
                    # for older tools that expect those filenames.
                    if (
                        family_key not in legacy_base_saved
                        and font_size == FONT_SIZES[0]
                        and abs(angle) < 1e-8
                    ):
                        Image.fromarray(normalized).save(
                            family_folder / f"{letter}.png"
                        )

                        if letter == LETTERS[-1]:
                            legacy_base_saved.add(family_key)

        print(
            f"Generated {len(LETTERS)} letters "
            f"at {len(FONT_SIZES)} sizes."
        )

    images_array = np.stack(
        all_images
    ).astype(np.uint8)

    labels_array = np.asarray(
        all_labels,
        dtype="<U1",
    )

    return (
        labels_array,
        images_array,
        np.asarray(all_families, dtype="<U80"),
        np.asarray(all_styles, dtype="<U80"),
        np.asarray(all_sizes, dtype=np.int16),
        np.asarray(all_rotations, dtype=np.float32),
        families,
    )


# -----------------------------------------------------------------------------
# Save combined templates
# -----------------------------------------------------------------------------


def main():
    TEMPLATES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    (
        labels,
        images,
        font_families,
        font_styles,
        font_sizes,
        rotation_degrees,
        families,
    ) = generate_templates()

    temporary_output = TEMPLATES_DIR / "templates_building.npz"

    np.savez_compressed(
        temporary_output,
        labels=labels,
        images=images,
        font_families=font_families,
        font_styles=font_styles,
        font_sizes=font_sizes,
        rotation_degrees=rotation_degrees,
    )

    temporary_output.replace(OUTPUT_FILE)

    print("\nTemplate generation completed successfully.")
    print(f"Number of font families: {len(families)}")
    print(f"Font families: {', '.join(families)}")
    print(f"Total templates: {len(images)}")
    print(f"Template dimensions: {images.shape}")
    print(f"Saved combined templates to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
