# embed_utils.py
import cv2
import numpy as np
import mediapipe as mp
import time

# insightface import - depends on your installation method
# This code uses insightface.app.FaceAnalysis
try:
    from insightface.app import FaceAnalysis
except Exception as e:
    FaceAnalysis = None
    print('Warning: insightface FaceAnalysis not available - ensure insightface is installed')

mp_face_detection = mp.solutions.face_detection

# Initialize MediaPipe once
mp_detector = mp_face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.5)

# Prepare insightface FaceAnalysis lazily
_face_app = None

def get_face_app():
    global _face_app
    if _face_app is None:
        try:
            _face_app = FaceAnalysis(name='antelope')
            _face_app.prepare(ctx_id=0)
        except Exception as e:
            print("Antelope model failed, falling back to buffalo_l:", e)
            _face_app = FaceAnalysis(name='buffalo_l')
            _face_app.prepare(ctx_id=0)
    return _face_app

def detect_faces_mediapipe(frame_bgr):
    """
    Returns list of bounding boxes (x1,y1,x2,y2) in pixel coordinates
    """
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    res = mp_detector.process(frame_rgb)
    h, w = frame_bgr.shape[:2]
    boxes = []
    if res.detections:
        for det in res.detections:
            loc = det.location_data.relative_bounding_box
            x1 = int(max(0, loc.xmin * w))
            y1 = int(max(0, loc.ymin * h))
            x2 = int(min(w, (loc.xmin + loc.width) * w))
            y2 = int(min(h, (loc.ymin + loc.height) * h))
            boxes.append((x1, y1, x2, y2))
    return boxes

def crop_and_align(frame, box, margin=0.3):
    x1, y1, x2, y2 = box
    w = x2 - x1
    h = y2 - y1
    mx = int(w * margin)
    my = int(h * margin)
    x1c = max(0, x1 - mx)
    y1c = max(0, y1 - my)
    x2c = min(frame.shape[1], x2 + mx)
    y2c = min(frame.shape[0], y2 + my)
    crop = frame[y1c:y2c, x1c:x2c].copy()
    return crop

def get_embedding_from_crop(crop_bgr):
    """
    Uses insightface FaceAnalysis.get to get representation.
    Returns np.ndarray (float32) or None.
    """
    try:
        face_app = get_face_app()
    except Exception as e:
        print('Error initializing face_app:', e)
        return None

    img = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    faces = face_app.get(img)
    if len(faces) > 0 and hasattr(faces[0], 'embedding'):
        emb = np.array(faces[0].embedding, dtype=np.float32)
        return emb
    else:
        return None
