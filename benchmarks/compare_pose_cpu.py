#!/usr/bin/env python3
import argparse, sys, time, urllib.request
from pathlib import Path
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from ultralytics import YOLO

PW, PH = 1080, 960
MP_PAIRS = [(11,12),(11,13),(13,15),(12,14),(14,16),(11,23),(12,24),(23,24),(23,25),(25,27),(24,26),(26,28)]
YL_PAIRS = [(5,6),(5,7),(7,9),(6,8),(8,10),(5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16)]
MP_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"

def ensure_mp_model(model_path):
    if model_path.exists():
        return model_path
    print("[INFO] Downloading MediaPipe Pose Landmarker Lite...")
    urllib.request.urlretrieve(MP_URL, model_path)
    return model_path

def fit_panel(img):
    h, w = img.shape[:2]
    target = PW / PH
    if w / h > target:
        nw = int(h * target)
        x0 = (w - nw) // 2
        img = img[:, x0:x0 + nw]
    else:
        nh = int(w / target)
        y0 = (h - nh) // 2
        img = img[y0:y0 + nh, :]
    return cv2.resize(img, (PW, PH), interpolation=cv2.INTER_AREA)

def draw_hud(panel, label, fps, ms, color, bottom=True):
    y1, y2 = (PH - 92, PH - 14) if bottom else (14, 92)
    overlay = panel.copy()
    cv2.rectangle(overlay, (24, y1), (PW - 24, y2), (16, 20, 30), -1)
    cv2.addWeighted(overlay, 0.78, panel, 0.22, 0, panel)
    cv2.rectangle(panel, (24, y1), (PW - 24, y2), color, 3)
    cv2.putText(panel, label, (46, y1 + 52), cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 3, cv2.LINE_AA)
    stats = f"{fps:4.1f} FPS | {ms:5.1f} ms"
    cv2.putText(panel, stats, (PW - 430, y1 + 52), cv2.FONT_HERSHEY_SIMPLEX, 1.05, (255, 255, 255), 3, cv2.LINE_AA)

def record_webcam(out_path, seconds):
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        sys.exit("[ERROR] Cannot open webcam. Pass an existing clip with --source path/to/video.mp4")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    fps = 30.0
    out_path.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    while time.time() - t0 < 3.0:
        ok, frame = cap.read()
        if not ok: continue
        frame = cv2.flip(frame, 1)
        rem = max(1, int(3.9 - (time.time() - t0)))
        cv2.putText(frame, f"GET READY: {rem}", (420, 360), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (0, 230, 255), 5)
        cv2.imshow("Senvo Benchmark Recorder", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"): sys.exit(0)

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    start = time.time()
    while True:
        elapsed = time.time() - start
        if elapsed >= seconds:
            break
        ok, frame = cap.read()
        if not ok: break
        frame = cv2.flip(frame, 1)
        writer.write(frame)
        cue = "1) FAST ARM MOVES" if elapsed < seconds * 0.45 else ("2) TURN SIDEWAYS (OCCLUSION)" if elapsed < seconds * 0.8 else "3) FACE CAMERA")
        disp = frame.copy()
        cv2.putText(disp, f"REC {elapsed:4.1f}/{seconds}s | {cue}", (30, 55), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 80, 255), 3)
        cv2.imshow("Senvo Benchmark Recorder", disp)
        if cv2.waitKey(1) & 0xFF == ord("q"): break

    cap.release()
    writer.release()
    cv2.destroyAllWindows()
    print(f"[OK] Raw clip saved: {out_path}")

def run_benchmark(src_path, out_path, model_dir):
    cap = cv2.VideoCapture(str(src_path))
    if not cap.isOpened():
        sys.exit(f"[ERROR] Cannot open video: {src_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    while True:
        ok, f = cap.read()
        if not ok: break
        frames.append(fit_panel(f))
    cap.release()
    if len(frames) < 10:
        sys.exit("[ERROR] Video too short.")
    print(f"[INFO] Loaded {len(frames)} frames at {fps:.1f} FPS. Starting fair sequential CPU benchmark...")

    mp_model = ensure_mp_model(model_dir / "pose_landmarker_lite.task")
    opts = mp_vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(mp_model)),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_poses=1,
    )
    mp_res, mp_ms = [], []
    with mp_vision.PoseLandmarker.create_from_options(opts) as lm:
        for i, f in enumerate(frames):
            rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts = int((i + 1) * 1000 / fps)
            t0 = time.perf_counter()
            res = lm.detect_for_video(img, ts)
            dt = (time.perf_counter() - t0) * 1000
            mp_ms.append(dt)
            mp_res.append(res.pose_landmarks[0] if res.pose_landmarks else None)
    print(f"[OK] MediaPipe pass done | Avg: {1000/(sum(mp_ms[3:])/len(mp_ms[3:])):.1f} FPS")

    yolo = YOLO(str(model_dir / "yolov8n-pose.pt"))
    for f in frames[:3]:
        yolo(f, verbose=False, device="cpu")
    yl_res, yl_ms = [], []
    for f in frames:
        t0 = time.perf_counter()
        res = yolo(f, verbose=False, device="cpu")
        dt = (time.perf_counter() - t0) * 1000
        yl_ms.append(dt)
        kps = res[0].keypoints
        if kps is not None and kps.xy is not None and len(kps.xy) > 0:
            xy = kps.xy[0].cpu().numpy()
            cf = kps.conf[0].cpu().numpy() if kps.conf is not None else [1.0] * len(xy)
            yl_res.append((xy, cf))
        else:
            yl_res.append(None)
    print(f"[OK] YOLOv8n-Pose pass done | Avg: {1000/(sum(yl_ms[3:])/len(yl_ms[3:])):.1f} FPS")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (PW, PH * 2))
    mp_det = yl_det = 0
    for i, base in enumerate(frames):
        top = base.copy()
        bot = base.copy()

        lms = mp_res[i]
        if lms:
            mp_det += 1
            pts = [(int(p.x * PW), int(p.y * PH), getattr(p, "visibility", 1.0)) for p in lms]
            for a, b in MP_PAIRS:
                if pts[a][2] > 0.4 and pts[b][2] > 0.4:
                    cv2.line(top, pts[a][:2], pts[b][:2], (230, 245, 0), 5)
            for idx in {x for p in MP_PAIRS for x in p}:
                if pts[idx][2] > 0.4:
                    cv2.circle(top, pts[idx][:2], 8, (0, 255, 140), -1)

        yk = yl_res[i]
        if yk:
            yl_det += 1
            xy, cf = yk
            for a, b in YL_PAIRS:
                if cf[a] > 0.4 and cf[b] > 0.4 and xy[a][0] > 1 and xy[b][0] > 1:
                    cv2.line(bot, (int(xy[a][0]), int(xy[a][1])), (int(xy[b][0]), int(xy[b][1])), (0, 165, 255), 5)
            for idx in {x for p in YL_PAIRS for x in p}:
                if cf[idx] > 0.4 and xy[idx][0] > 1:
                    cv2.circle(bot, (int(xy[idx][0]), int(xy[idx][1])), 8, (0, 220, 255), -1)

        s_mp = sum(mp_ms[max(0, i-4):i+1]) / min(i+1, 5)
        s_yl = sum(yl_ms[max(0, i-4):i+1]) / min(i+1, 5)
        draw_hud(top, "MEDIAPIPE POSE LITE", 1000.0 / max(s_mp, 0.1), s_mp, (230, 245, 0), bottom=True)
        draw_hud(bot, "YOLOV8N-POSE", 1000.0 / max(s_yl, 0.1), s_yl, (0, 165, 255), bottom=False)

        frame_out = cv2.vconcat([top, bot])
        cv2.line(frame_out, (0, PH), (PW, PH), (255, 255, 255), 4)
        writer.write(frame_out)
    writer.release()

    avg_mp = sum(mp_ms[3:]) / len(mp_ms[3:])
    avg_yl = sum(yl_ms[3:]) / len(yl_ms[3:])
    print("\n=== CPU BENCHMARK SUMMARY ===")
    print(f"| Model               | Avg FPS | Avg Latency | Detection Rate |")
    print(f"|---------------------|--------:|------------:|---------------:|")
    print(f"| MediaPipe Pose Lite | {1000/avg_mp:7.1f} | {avg_mp:8.1f} ms | {100*mp_det/len(frames):13.1f}% |")
    print(f"| YOLOv8n-Pose        | {1000/avg_yl:7.1f} | {avg_yl:8.1f} ms | {100*yl_det/len(frames):13.1f}% |")
    print(f"\n[SUCCESS] Split-screen video saved: {out_path}\n")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="webcam", help="'webcam' or path to mp4")
    ap.add_argument("--seconds", type=int, default=15)
    ap.add_argument("--out", default=str(Path.home() / "ai-space-studio/media/raw/bench_split_raw.mp4"))
    args = ap.parse_args()
    raw = Path.home() / "ai-space-studio/media/raw/bench_raw.mp4" if args.source == "webcam" else Path(args.source).expanduser()
    if args.source == "webcam":
        record_webcam(raw, args.seconds)
    run_benchmark(raw, Path(args.out).expanduser(), Path(__file__).parent)
