import hashlib
import json
import time
from typing import List
import numpy as np
import requests
from config import IPFS_API_URL, IPFS_GATEWAY, IPFS_TIMEOUT


class IPFSInterface:
    def __init__(self, api_url: str = IPFS_API_URL, gateway: str = IPFS_GATEWAY):
        self.api_url = api_url
        self.gateway = gateway
        self.available = self._check_connection()

    def _check_connection(self) -> bool:
        try:
            r = requests.post(f"{self.api_url}/version", timeout=IPFS_TIMEOUT)
            return r.status_code == 200
        except Exception:
            print("[IPFS] Non disponibile")
            return False

    def store_weights(self, weights: List[np.ndarray]) -> str:
        data = {
            "weights": [w.tolist() for w in weights],
            "timestamp": time.time()
        }
        serialized = json.dumps(data).encode("utf-8")
        if not self.available:
            raise Exception("IPFS non disponibile")
        response = requests.post(
            f"{self.api_url}/add",
            files={"file": serialized},
            timeout=IPFS_TIMEOUT
        )
        response.raise_for_status()
        return response.json()["Hash"]

    def retrieve_weights(self, cid: str) -> List[np.ndarray]:
        if not self.available:
            raise Exception("IPFS non disponibile")
        response = requests.get(
            f"{self.gateway}/{cid}",
            timeout=IPFS_TIMEOUT
        )
        response.raise_for_status()
        parsed = json.loads(response.content.decode("utf-8"))
        return [np.array(w) for w in parsed["weights"]]

    def compute_hash(self, weights: List[np.ndarray]) -> bytes:
        serialized = json.dumps([w.tolist() for w in weights]).encode("utf-8")
        return hashlib.sha256(serialized).digest()
