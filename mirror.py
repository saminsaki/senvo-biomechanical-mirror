import os
import time
import cv2
import numpy as np
import pygame
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_PATH = "pose_landmarker_lite.task"

BODY_CONNECTIONS = [
    (11, 12),
    (11, 13), (13, 15),
    (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 31),
    (24, 26), (26, 28), (28, 32),
]


def init_audio():
    try:
        pygame.mixer.init()
        return True
    except Exception as e:
        print(f"Audio init warning: {e}")
        return False


def play_voice(audio_ok, lang, event, force=False):
    if not audio_ok:
        return
    path = os.path.join("voices", f"{lang}_{event}.mp3")
    if not os.path.exists(path):
        return
    if not force and pygame.mixer.music.get_busy():
        return
    try:
        pygame.mixer.music.load(path)
        pygame.mixer.music.play()
    except Exception:
        pass


def calculate_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
    angle = np.abs(radians * 180.0 / np.pi)
    return 360.0 - angle if angle > 180.0 else angle


def main():
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model file '{MODEL_PATH}' not found.")
        return

    audio_ok = init_audio()

    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    counter = 0
    stage = "DOWN"
    lang = "en"  # 'en' برای یوتیوب انگلیسی، 'fa' برای ریلز و کلینیک‌های ایران
    feedback = "READY - LIFT RIGHT ARM"
    feedback_color = (0, 255, 180)
    privacy_mode = False
    last_ts = 0
    last_warn_voice = 0.0
    prev_time = time.monotonic()

    play_voice(audio_ok, lang, "start", force=True)

    try:
        with vision.PoseLandmarker.create_from_options(options) as detector:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                frame = cv2.flip(frame, 1)
                h, w, _ = frame.shape
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

                now_ms = int(time.monotonic() * 1000)
                if now_ms <= last_ts:
                    now_ms = last_ts + 1
                last_ts = now_ms

                result = detector.detect_for_video(mp_image, now_ms)
                canvas = np.full((h, w, 3), (18, 20, 28), dtype=np.uint8) if privacy_mode else frame.copy()

                progress = 0
                posture_warning = False

                if result.pose_landmarks:
                    lm = result.pose_landmarks[0]
                    points = {}
                    for idx, p in enumerate(lm):
                        vis = p.visibility if p.visibility is not None else 1.0
                        if vis > 0.5:
                            points[idx] = (int(p.x * w), int(p.y * h))

                    # تشخیص کج شدن شانه‌ها
                    if 11 in points and 12 in points:
                        if abs(lm[11].y - lm[12].y) > 0.065:
                            posture_warning = True

                    # تحلیل زاویه آرنج دست راست (11، 13، 15 در تصویر آینه‌ای)
                    if 11 in points and 13 in points and 15 in points:
                        shoulder = [lm[11].x * w, lm[11].y * h]
                        elbow = [lm[13].x * w, lm[13].y * h]
                        wrist = [lm[15].x * w, lm[15].y * h]

                        angle = calculate_angle(shoulder, elbow, wrist)
                        progress = int(np.interp(angle, (40, 155), (100, 0)))

                        if angle > 150:
                            stage = "DOWN"
                            if not posture_warning:
                                feedback = "CURL UP"
                                feedback_color = (255, 220, 0)
                        if angle < 45 and stage == "DOWN":
                            stage = "UP"
                            counter += 1
                            if counter % 5 == 0:
                                feedback = f"AWESOME! {counter} REPS COMPLETED"
                                play_voice(audio_ok, lang, "milestone", force=True)
                            else:
                                feedback = "GREAT REP!"
                                play_voice(audio_ok, lang, "rep", force=True)
                            feedback_color = (0, 255, 140)

                        cv2.putText(
                            canvas,
                            f"{int(angle)} deg",
                            (points[13][0] + 15, points[13][1]),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.75,
                            (255, 255, 255),
                            2,
                            cv2.LINE_AA,
                        )

                    line_color = (60, 60, 255) if posture_warning else (255, 220, 0)
                    joint_color = (0, 80, 255) if posture_warning else (0, 255, 180)

                    for s_idx, e_idx in BODY_CONNECTIONS:
                        if s_idx in points and e_idx in points:
                            cv2.line(canvas, points[s_idx], points[e_idx], line_color, 3, cv2.LINE_AA)

                    for idx in {11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28}:
                        if idx in points:
                            cv2.circle(canvas, points[idx], 7, joint_color, -1, cv2.LINE_AA)
                            cv2.circle(canvas, points[idx], 10, (255, 255, 255), 2, cv2.LINE_AA)

                if posture_warning:
                    feedback = "FIX POSTURE: LEVEL SHOULDERS!"
                    feedback_color = (60, 60, 255)
                    cv2.rectangle(canvas, (0, 60), (w - 1, h - 1), (40, 40, 255), 8)
                    now_sec = time.monotonic()
                    if now_sec - last_warn_voice > 4.0:
                        play_voice(audio_ok, lang, "posture")
                        last_warn_voice = now_sec

                curr_time = time.monotonic()
                fps = 1.0 / max(curr_time - prev_time, 1e-5)
                prev_time = curr_time

                # نوار وضعیت بالای صفحه
                cv2.rectangle(canvas, (0, 0), (w, 60), (15, 17, 24), -1)
                mode_label = "PRIVACY: ON" if privacy_mode else "PRIVACY: OFF"
                lang_label = "VOICE: EN" if lang == "en" else "VOICE: FA"
                cv2.putText(
                    canvas,
                    f"SENVO LAB | AI COACH  |  FPS:{int(fps)}  |  {lang_label}(L)  |  {mode_label}(P)  |  Reset(R)  |  Quit(Q)",
                    (18, 38),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.58,
                    (0, 255, 180),
                    2,
                    cv2.LINE_AA,
                )

                # کارت شمارنده
                cv2.rectangle(canvas, (20, 80), (260, 220), (15, 17, 24), -1)
                cv2.rectangle(canvas, (20, 80), (260, 220), (0, 255, 180), 2)
                cv2.putText(canvas, "REPS", (40, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180, 180, 190), 2)
                cv2.putText(canvas, str(counter), (40, 195), cv2.FONT_HERSHEY_SIMPLEX, 2.3, (255, 255, 255), 4)
                cv2.putText(canvas, f"STAGE: {stage}", (135, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 220, 0), 2)

                # نوار فیدبک پایین صفحه
                cv2.rectangle(canvas, (20, h - 75), (w - 20, h - 20), (15, 17, 24), -1)
                cv2.putText(canvas, feedback, (40, h - 38), cv2.FONT_HERSHEY_SIMPLEX, 0.85, feedback_color, 2, cv2.LINE_AA)

                # نوار پیشرفت عمودی
                bar_top, bar_bottom = 120, h - 120
                bar_fill = int(np.interp(progress, (0, 100), (bar_bottom, bar_top)))
                cv2.rectangle(canvas, (w - 55, bar_top), (w - 25, bar_bottom), (40, 44, 56), -1)
                cv2.rectangle(canvas, (w - 55, bar_fill), (w - 25, bar_bottom), (0, 255, 180), -1)
                cv2.rectangle(canvas, (w - 55, bar_top), (w - 25, bar_bottom), (255, 255, 255), 2)
                cv2.putText(canvas, f"{progress}%", (w - 75, bar_top - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

                cv2.imshow("Senvo Lab - Biomechanical Coach v0.3", canvas)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("p"):
                    privacy_mode = not privacy_mode
                elif key == ord("l"):
                    lang = "fa" if lang == "en" else "en"
                    play_voice(audio_ok, lang, "start", force=True)
                elif key == ord("r"):
                    counter = 0
                    feedback = "COUNTER RESET"
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if audio_ok:
            pygame.mixer.quit()


if __name__ == "__main__":
    main()
