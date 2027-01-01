"""Check the public production API after Vercel has promoted a deployment."""
import json
import math
from pathlib import Path
import sys
import time
from urllib.request import Request, urlopen

API = "https://tribionode.vercel.app/api/"
SCHEMA = json.loads((Path(__file__).resolve().parents[1] / "backend/unified_schema.json").read_bytes())


def request(route, body=None):
    payload = json.dumps(body).encode() if body else None
    req = Request(API + route, data=payload, headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=30) as response:
        return json.load(response)


def check(sha):
    health = request("health")
    if health.get("release") != sha:
        raise RuntimeError(f"Waiting for {sha}. Live commit is {health.get('release')}")
    if not health["modelLoaded"] or health["checkpointSha256"] != SCHEMA["checkpoint"]:
        raise RuntimeError("Unexpected Unified checkpoint")

    result = request("predict", {"smiles": "CC(=O)Nc1ccc(O)cc1"})
    outputs = result["endpoints"]
    gates = result["gates"]
    solubility = result["predictions"]["fused"]
    if not (result["success"] and result["modelSource"] == health["engine"]
            and set(outputs["binary"]) == set(SCHEMA["binary"])
            and set(outputs["regression"]) == set(SCHEMA["regression"])
            and set(outputs["category"]["probabilities"]) == set(SCHEMA["classes"])
            and len(gates) == 3 and min(gates) >= 0 and math.isclose(sum(gates), 1, abs_tol=1e-6)
            and math.isclose(solubility, -1.17080748, abs_tol=0.001)):
        raise RuntimeError("Unexpected Unified prediction for paracetamol")
    print(f"Verified {sha}, {health['engine']}, paracetamol logS {solubility:.4f}")


if __name__ == "__main__":
    for attempt in range(6):
        try:
            check(sys.argv[1])
            break
        except (OSError, RuntimeError) as error:
            if attempt == 5:
                raise
            print(error, flush=True)
            time.sleep(5)
