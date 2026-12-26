# AR Word Search Solver

Classical computer vision only (Python, OpenCV, NumPy).

## التشغيل
```
pip install -r requirements.txt
python -m ar_wordsearch --source 0 --words data/input/words.txt        # كاميرا
python -m ar_wordsearch --source data/input/videos/17.mp4              # فيديو
python -m ar_wordsearch --source data/input/images                     # مجلد صور
python run_video.py                                                    # الفيديو المحدد داخل الملف
python -m unittest discover -s tests -v                                # الاختبارات
```
خيارات: `--mirror` للكاميرا التي تعكس الصورة، `--debug`، `--save out.mp4`، `--no-display`.
المفاتيح: P إيقاف مؤقت، S لقطة، R إعادة من الصفر، D عرض الحروف، Q خروج.

## كيف يعمل
- `lattice.py`: يجد خلايا الشبكة المسطّرة (adaptive threshold + contours)، ومنها الحجم والـ homography.
  إذا لم توجد خطوط يُستعمل الكاشف المعتمد على الحروف في `grid.py`.
- `letters.py`: Template matching مع ميزات شكلية، ثم مقارنة ثانية للحروف المتقاربة في منطقة اختلافها.
- `app.py`: الحالات SEARCH, LOCK, READ, TRACK, LOST، تتبّع Lucas-Kanade + RANSAC،
  قراءة في thread منفصل، تصويت لكل خلية، إخفاء الخط فوق الخلايا المغطاة.
- `solver.py`: البحث بالاتجاهات الثمانية. يُرسم خط واحد فقط لكل كلمة.

## حدود معروفة
- الخطوط المائلة (italic) تزيد أخطاء القراءة.
- الشبكة بدون خطوط خلايا أبطأ بكثير في القراءة الأولى.
- يجب أن تكون الشبكة كاملة داخل الصورة.
- لم يُختبر على كاميرا حية بعد.

## T6 (from scratch, NumPy only)
```
python tools/compare_t6.py                  # مقارنة مع OpenCV -> results/t6_comparison.json
python -m unittest discover -s tests -v
```
الملفات في `ar_wordsearch/scratch/`، وهي منفصلة عن التطبيق. الأجوبة النظرية في `T6_ANSWERS.md`.

## لقطات الاختبار وقياس الدقة
```
python run_video.py --source 0     # S يحفظ لقطة خام في results/snapshots
python evaluate_snapshots.py --words data/input/words_example_2.txt
```
عدّل data/input/ground_truth.txt ليطابق الورقة (الموجود حالياً لورقة example_2).
