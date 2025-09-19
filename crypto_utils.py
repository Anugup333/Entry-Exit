# crypto_utils.py
import base64
import os
from cryptography.fernet import Fernet

# Load or create a secret key
FERNET_KEY = os.environ.get("FERNET_KEY")
if not FERNET_KEY:
    # Generate a new key if not set
    FERNET_KEY = Fernet.generate_key().decode()
    print(f"[crypto_utils] No FERNET_KEY set, generated new key: {FERNET_KEY}")
    print("⚠️  Save this key and set it in your environment: export FERNET_KEY=<above-key>")
fernet = Fernet(FERNET_KEY.encode() if isinstance(FERNET_KEY, str) else FERNET_KEY)

def encrypt_embedding(embedding):
    """
    Encrypts a NumPy embedding array into a base64 string.
    """
    import numpy as np
    emb_bytes = embedding.astype("float32").tobytes()
    token = fernet.encrypt(emb_bytes)
    return base64.b64encode(token).decode()

def decrypt_embedding(enc_str):
    """
    Decrypts a stored base64 embedding string back into a NumPy array.
    """
    import numpy as np
    token = base64.b64decode(enc_str)
    emb_bytes = fernet.decrypt(token)
    emb = np.frombuffer(emb_bytes, dtype="float32")
    return emb
