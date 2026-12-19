# Senvo Biomechanical Mirror (Prototype #01)

Local-first, privacy-aware **Physical AI** prototype for real-time biomechanical pose tracking, posture asymmetry alerts, and bilingual voice coaching (**Python + OpenCV + MediaPipe**).

- **Demo:** https://youtube.com/@SenvoLab
- **Updates:** https://instagram.com/senvo.ir

## Quickstart (Ubuntu / Linux)
```bash
git clone https://github.com/saminsaki/senvo-biomechanical-mirror.git
cd senvo-biomechanical-mirror
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
curl -L -o pose_landmarker_lite.task https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task
python build_voices.py
python mirror.py
```

## License
MIT License. See LICENSE for details.
