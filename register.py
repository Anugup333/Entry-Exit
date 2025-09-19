"""
register.py - Register a new person with their face embedding
Usage:
    python register.py "Alice" --camera_index 0
"""
import argparse
import time
import cv2
import numpy as np
from sqlalchemy.orm import Session
from models import Person, engine
from embed_utils import get_face_app
from crypto_utils import encrypt_embedding

def capture_embedding(name: str, camera_index: int = 0, num_frames: int = 10):
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(f"ERROR: Could not open camera {camera_index}")
        return None

    print("Starting capture. Position subject in front of camera.")
    app = get_face_app()
    collected = []

    while len(collected) < num_frames:
        ret, frame = cap.read()
        if not ret:
            continue

        faces = app.get(frame)
        if len(faces) == 0:
            cv2.putText(frame, "No face detected", (30, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        else:
            # pick the largest face
            faces.sort(key=lambda f: f.bbox[2]*f.bbox[3], reverse=True)
            face = faces[0]
            emb = face.normed_embedding
            if emb is not None:
                collected.append(emb)
                cv2.putText(frame, f"Captured {len(collected)}/{num_frames}",
                            (30, 30), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (0, 255, 0), 2)

        cv2.imshow("Register", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

    if len(collected) == 0:
        print("No embeddings collected.")
        return None

    # average for stability
    emb = np.mean(collected, axis=0)
    return emb

def store_embedding(name: str, emb: np.ndarray):
    enc = encrypt_embedding(emb)
    with Session(engine) as session:
        person = Person(name=name, embedding=enc)
        session.add(person)
        session.commit()
        print(f"[OK] Stored embedding for {name} in DB (id={person.id})")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name", help="Person's name")
    parser.add_argument("--camera_index", type=int, default=0,
                        help="Camera index (default 0)")
    args = parser.parse_args()

    emb = capture_embedding(args.name, args.camera_index)
    if emb is not None:
        store_embedding(args.name, emb)

if __name__ == "__main__":
    main()
