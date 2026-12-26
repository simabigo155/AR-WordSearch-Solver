"""تشغيل سريع: غيّر VIDEO ثم شغّل الملف.

VIDEO = "data/input/videos/17.mp4"   فيديو
VIDEO = 0                            كاميرا الحاسوب (1 لكاميرا ثانية)
أو من الطرفية:  python run_video.py --source 0
"""
from ar_wordsearch.app import main

VIDEO = "data/input/videos/17.mp4"

if __name__ == "__main__":
    main(source=VIDEO)
