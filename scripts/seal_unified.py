"""Prepare authenticated ONNX files for Git without distributing the checkpoint key."""
import json
import os
from pathlib import Path

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

BASE = Path(__file__).resolve().parents[1] / "backend"


def seal():
    checkpoint = json.loads((BASE / "unified_schema.json").read_bytes())["checkpoint"]
    cipher = AESGCM(bytes.fromhex(os.environ["TRIBIONODE_MODEL_KEY"]))
    for name in ("unified_language.onnx", "unified_model.onnx"):
        data = (BASE / name).read_bytes()
        nonce = os.urandom(12)
        context = (checkpoint + "/" + name).encode()
        payload = nonce + cipher.encrypt(nonce, data, context)
        (BASE / (name + ".enc")).write_bytes(payload)


if __name__ == "__main__":
    seal()
