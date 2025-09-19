# app.py
import os
import base64
from datetime import datetime
from flask import Flask, request, jsonify, send_from_directory
from flask_socketio import SocketIO
from sqlalchemy import Column, Integer, String, LargeBinary, DateTime
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from sqlalchemy import create_engine
from cryptography.fernet import Fernet
import numpy as np

# -----------------------------------------------------------
# Config - tune these
# -----------------------------------------------------------
DATABASE_URL = os.environ.get("DATABASE_URL", "sqlite:///faces.db")
FERNET_KEY = os.environ.get("FERNET_KEY")  # MUST be set in prod
if FERNET_KEY is None:
    # For development only - generate temporary key (don't do in prod)
    FERNET_KEY = Fernet.generate_key().decode()
fernet = Fernet(FERNET_KEY.encode())

API_KEYS = set([os.environ.get("CAMERA_API_KEY", "dev-camera-key")])  # simple api-key auth
MATCH_THRESHOLD = float(os.environ.get("MATCH_THRESHOLD", 0.45))  # cosine distance threshold (tune)

# -----------------------------------------------------------
# Flask + SocketIO + DB setup
# -----------------------------------------------------------
app = Flask(__name__, static_folder="static", static_url_path="/static")
socketio = SocketIO(app, cors_allowed_origins="*")

engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
Base = declarative_base()
SessionLocal = sessionmaker(bind=engine)

class Person(Base):
    __tablename__ = "people"
    id = Column(Integer, primary_key=True)
    name = Column(String, unique=False)
    embedding = Column(LargeBinary)  # encrypted bytes
    created_at = Column(DateTime, default=datetime.utcnow)

class Event(Base):
    __tablename__ = "events"
    id = Column(Integer, primary_key=True)
    person_id = Column(Integer, nullable=True)
    name = Column(String, nullable=True)
    camera = Column(String)  # "entry" or "exit" or camera id
    timestamp = Column(DateTime, default=datetime.utcnow)

Base.metadata.create_all(engine)

# -----------------------------------------------------------
# Helpers: encryption + embeddings decode
# -----------------------------------------------------------
def encrypt_embedding(vec: np.ndarray) -> bytes:
    arr_bytes = vec.astype(np.float32).tobytes()
    token = fernet.encrypt(arr_bytes)
    return token

def decrypt_embedding(token: bytes) -> np.ndarray:
    raw = fernet.decrypt(token)
    arr = np.frombuffer(raw, dtype=np.float32)
    return arr

def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    # returns 1 - cosine_similarity
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    aa = a / (np.linalg.norm(a) + 1e-10)
    bb = b / (np.linalg.norm(b) + 1e-10)
    return 1.0 - float(np.dot(aa, bb))

# Simple API key check for camera clients
def require_api_key(req):
    key = req.headers.get("Authorization", "")
    if key.startswith("Bearer "):
        key = key[len("Bearer "):]
    return key in API_KEYS

# -----------------------------------------------------------
# Endpoints
# -----------------------------------------------------------
@app.route("/api/register", methods=["POST"])
def register_person():
    """
    JSON: {
      "name": "Alice",
      "embedding": "<base64 of float32 bytes>"
    }
    """
    if not require_api_key(request):
        return jsonify({"error": "unauthorized"}), 401

    data = request.get_json()
    name = data.get("name")
    emb_b64 = data.get("embedding")
    if not name or not emb_b64:
        return jsonify({"error": "missing parameters"}), 400

    emb_bytes = base64.b64decode(emb_b64)
    # encrypt and store
    enc = fernet.encrypt(emb_bytes)
    db = SessionLocal()
    person = Person(name=name, embedding=enc)
    db.add(person)
    db.commit()
    db.refresh(person)
    db.close()
    return jsonify({"id": person.id, "name": person.name})

@app.route("/api/identify", methods=["POST"])
def identify_event():
    """
    Called by camera monitor, gives an embedding, backend finds best match and logs an event.
    JSON: {
      "camera": "entry",
      "embedding": "<base64 of float32 bytes>"
    }
    """
    if not require_api_key(request):
        return jsonify({"error": "unauthorized"}), 401

    data = request.get_json()
    emb_b64 = data.get("embedding")
    camera = data.get("camera", "unknown")
    if emb_b64 is None:
        return jsonify({"error": "missing embedding"}), 400

    emb_bytes = base64.b64decode(emb_b64)
    probe = np.frombuffer(emb_bytes, dtype=np.float32)

    db = SessionLocal()
    people = db.query(Person).all()
    best = None
    best_dist = 10.0
    for p in people:
        try:
            ref = decrypt_embedding(p.embedding)
            d = cosine_distance(probe, ref)
            if d < best_dist:
                best_dist = d
                best = p
        except Exception:
            continue
    person_id = None
    name = None
    matched = False
    if best is not None and best_dist <= MATCH_THRESHOLD:
        person_id = best.id
        name = best.name
        matched = True

    # log event
    evt = Event(person_id=person_id, name=name, camera=camera)
    db.add(evt)
    db.commit()
    db.refresh(evt)
    db.close()

    payload = {
        "event_id": evt.id,
        "person_id": person_id,
        "name": name,
        "camera": camera,
        "timestamp": evt.timestamp.isoformat(),
        "matched": matched,
        "distance": best_dist
    }
    # push to connected web clients
    socketio.emit("event", payload)
    return jsonify(payload)

@app.route("/api/people", methods=["GET"])
def list_people():
    db = SessionLocal()
    people = db.query(Person).all()
    out = [{"id": p.id, "name": p.name, "created_at": p.created_at.isoformat()} for p in people]
    db.close()
    return jsonify(out)

@app.route("/api/events", methods=["GET"])
def list_events():
    db = SessionLocal()
    events = db.query(Event).order_by(Event.timestamp.desc()).limit(200).all()
    out = [{"id": e.id, "person_id": e.person_id, "name": e.name, "camera": e.camera, "timestamp": e.timestamp.isoformat()} for e in events]
    db.close()
    return jsonify(out)

# Serve a simple dashboard
@app.route("/")
def index():
    return send_from_directory("static", "index.html")

if __name__ == "__main__":
    # For development. In prod, run behind gunicorn + eventlet/gevent and nginx.
    socketio.run(app, host="0.0.0.0", port=5000)
