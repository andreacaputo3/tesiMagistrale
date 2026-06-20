import json
import os
from typing import Any, Dict
from config import STATE_DIR


def state_path(client_id: int) -> str:
    os.makedirs(STATE_DIR, exist_ok=True)
    return os.path.join(STATE_DIR, f"state_client_{client_id}.json")


def save_state(client_id: int, state: Dict[str, Any]) -> None:
    with open(state_path(client_id), "w", encoding="utf-8") as f:
        json.dump(state, f)


def load_state(client_id: int) -> Dict[str, Any] | None:
    path = state_path(client_id)
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
