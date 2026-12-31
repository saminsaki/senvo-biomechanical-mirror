# Senvo Biomechanical Mirror (Prototype #01)

Local-first, privacy-aware **Physical AI** prototype for real-time biomechanical pose tracking, posture asymmetry alerts, and bilingual voice coaching — running 100% offline on consumer hardware (**Ubuntu / CPU-only**).

- **34s Demo (YouTube Short):** [I Replaced a $5,000 AI Mirror With Python & a Webcam (Zero Cloud)](https://youtube.com/shorts/R_FKc1Hy40g)
- **38s CPU Benchmark (YouTube Short):** [MediaPipe vs YOLOv8-Pose on Laptop CPU (9.5x Speed Gap)](https://youtube.com/shorts/G_ghP0Fmtfw)
- **Lab Channel:** [youtube.com/@SenvoLab](https://youtube.com/@SenvoLab)
- **Updates:** [instagram.com/senvo.ir](https://instagram.com/senvo.ir)

## Key Features

| Feature | Implementation |
| :--- | :--- |
| **Real-Time Pose & Rep Counting** | Monocular upper-body tracking and joint angle computation via MediaPipe Pose Landmarker Lite |
| **Posture Asymmetry Alerts** | Live shoulder alignment monitoring with visual + audio cues |
| **Privacy-First Mode (`P`)** | Strips raw webcam pixels; only skeleton geometry is rendered in local RAM (Zero Cloud) |
| **Bilingual Voice Coaching (`L`)** | Local offline voice feedback generated via `build_voices.py` |

## Quickstart (Ubuntu / Linux)

```bash
git clone https://github.com/saminsaki/senvo-biomechanical-mirror.git
cd senvo-biomechanical-mirror
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# Download MediaPipe Pose Landmarker Lite model
curl -L -o pose_landmarker_lite.task \
  https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task

# Generate local voice assets and run
python build_voices.py
python mirror.py
```

## CPU Benchmark: MediaPipe vs. YOLOv8n-Pose

- **Watch the 38s Split-Screen Test:** [https://youtube.com/shorts/G_ghP0Fmtfw](https://youtube.com/shorts/G_ghP0Fmtfw)

Sequential CPU-only benchmark on Ubuntu Linux (same 150-frame webcam clip covering fast arm motion and a 90-degree sideways occlusion test, run one model at a time):

| Model | Avg FPS | Avg Latency | Detection Rate |
| :--- | :---: | :---: | :---: |
| **MediaPipe Pose Lite** | **45.7** | **21.9 ms** | 98.7% |
| **YOLOv8n-Pose** | 4.8 | 207.1 ms | **100.0%** |

Reproduce locally:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install ultralytics
python benchmarks/compare_pose_cpu.py --seconds 15
```

## License

Distributed under the MIT License. See `LICENSE` for details.
