# dual_monitor.py
import argparse
import threading
import time
import base64
import signal
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import requests

from embed_utils import detect_faces_mediapipe, crop_and_align, get_embedding_from_crop

# ------------------------- Config -------------------------
DEFAULT_BACKEND = "http://localhost:5000"
API_KEY = "dev-camera-key"
DEBOUNCE_SECONDS = 3.0

# -------------------- Helper: send to backend --------------------
def send_embedding(emb: np.ndarray, camera_label: str, backend: str, api_key: str, timeout=5):
    emb_bytes = emb.astype(np.float32).tobytes()
    emb_b64 = base64.b64encode(emb_bytes).decode()
    payload = {"camera": camera_label, "embedding": emb_b64}
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    try:
        r = requests.post(f"{backend}/api/identify", json=payload, headers=headers, timeout=timeout)
        if r.status_code == 200:
            return r.json()
        else:
            print(f"Backend returned {r.status_code}: {r.text}")
            return None
    except Exception as e:
        print("Error sending to backend:", e)
        return None

# -------------------- Camera processing loop --------------------
def camera_loop(camera_index: int, camera_label: str, backend: str, api_key: str, stop_event):
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(f"ERROR: Camera index {camera_index} could not be opened.")
        return

    last_seen = {}
    window_name = f"Monitor {camera_label} (cam {camera_index})"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    try:
        while not stop_event.is_set():
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.1)
                continue

            boxes = detect_faces_mediapipe(frame)
            for box in boxes:
                x1, y1, x2, y2 = box
                crop = crop_and_align(frame, box)
                emb = get_embedding_from_crop(crop)
                if emb is None:
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    cv2.putText(frame, "NoEmbed", (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                    continue

                res = send_embedding(emb, camera_label, backend, api_key)
                if res is None:
                    label = "Err"
                    color = (0, 0, 255)
                else:
                    matched = res.get("matched", False)
                    person_id = res.get("person_id")
                    name = res.get("name") or "Unknown"
                    distance = res.get("distance", 0.0)
                    label = f"{name} ({distance:.3f})"
                    color = (0, 255, 0) if matched else (0, 0, 255)

                    if person_id is not None:
                        last_time = last_seen.get(person_id, 0)
                        now = time.time()
                        if now - last_time < DEBOUNCE_SECONDS:
                            pass
                        else:
                            last_seen[person_id] = now

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            cv2.imshow(window_name, frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                stop_event.set()
                break

            time.sleep(0.01)

    except KeyboardInterrupt:
        stop_event.set()
    finally:
        cap.release()
        cv2.destroyWindow(window_name)
        print(f"Camera loop for {camera_label} stopped.")

# -------------------- CLI & runner --------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cameras', type=int, nargs='+', required=True,
                        help='Camera indices to open (space separated). Example: --cameras 0 1')
    parser.add_argument('--labels', nargs='+', required=True,
                        help='Labels for cameras in same order as --cameras. Example: --labels entry exit')
    parser.add_argument('--backend', type=str, default=DEFAULT_BACKEND)
    parser.add_argument('--api-key', type=str, default=API_KEY)
    args = parser.parse_args()

    if len(args.cameras) != len(args.labels):
        print('Number of cameras must match number of labels')
        sys.exit(1)

    stop_event = threading.Event()

    def _signal_handler(sig, frame):
        print('Signal received, stopping...')
        stop_event.set()

    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)

    with ThreadPoolExecutor(max_workers=len(args.cameras)) as exe:
        futures = []
        for cam_idx, cam_label in zip(args.cameras, args.labels):
            futures.append(exe.submit(camera_loop, cam_idx, cam_label, args.backend, args.api_key, stop_event))

        try:
            while not stop_event.is_set():
                time.sleep(0.5)
        except KeyboardInterrupt:
            stop_event.set()

    print('All camera threads terminated.')

if __name__ == '__main__':
    main()
