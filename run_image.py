
import cv2
from pathlib import Path
from ar_wordsearch.pipeline import WordSearchPipeline


# ==================================================
# اختاري الصورة المراد اختبارها بتغيير هذا الاسم فقط
# ==================================================

IMAGE_NAME = "example_1.png"


# ==================================================
# إنشاء النظام وقراءة الصورة
# ==================================================

p = WordSearchPipeline()

image_path = Path("data/input/images") / IMAGE_NAME

img = cv2.imread(str(image_path))

if img is None:
    raise FileNotFoundError(f"Could not load image: {image_path}")


# ==================================================
# معالجة الصورة
# ==================================================

r = p.process_image(img, words_file="data/input/words.txt")


# ==================================================
# عرض النتائج
# ==================================================

print("\nGrid information:")
print(r["rows"], "x", r["cols"], "| rotation:", r["rotation"])

print("\nRecognized letters:")

for row in r["letter_grid"]:
    print(" ".join(row))


print("\nWord search results:")

for w in r["word_search_results"]:
    print(
        w["word"],
        w["status"],
        [(m["start"], m["direction"]) for m in w["matches"][:1]]
    )


# ==================================================
# حفظ النتيجة باسم خاص بالصورة
# ==================================================

output_dir = Path("results")
output_dir.mkdir(parents=True, exist_ok=True)

output_path = output_dir / f"{Path(IMAGE_NAME).stem}_warped.png"

cv2.imwrite(str(output_path), r["grid_visualization"])

print(f"\nSaved result to: {output_path}")
