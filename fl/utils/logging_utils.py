import csv
import os
from typing import Iterable, Dict, Any
from config import RESULTS_DIR


def ensure_results_dir() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)


def result_path(filename: str) -> str:
    ensure_results_dir()
    return os.path.join(RESULTS_DIR, filename)


def append_csv_row(filename: str, header: Iterable[str], row: Iterable[Any]) -> None:
    path = result_path(filename)
    file_exists = os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(list(header))
        writer.writerow(list(row))


def log_aggregation_decision(round_id: int, cid: int, distance: float, threshold: float, similarity: float, sim_threshold: float, decision: str, reason: str) -> None:
    append_csv_row(
        "aggregation_debug_history.csv",
        ["round", "client", "distance", "distance_threshold", "cosine", "cosine_threshold", "decision", "reason"],
        [round_id, cid, distance, threshold, similarity, sim_threshold, decision, reason],
    )

def log_trust_reward(
    round_id: int,
    client_id: int,
    trust: int,
    reward: int,
    updates: int,
) -> None:
    append_csv_row(
        "trust_reward_history.csv",
        ["round", "client", "trust", "reward", "updates"],
        [round_id, client_id, trust, reward, updates],
    )

def log_metric(
    round_id: int,
    client_id: int,
    aggregator_id: int,
    loss: float,
    accuracy: float,
) -> None:
    append_csv_row(
        f"metrics_client_{client_id}.csv",
        ["round", "client", "aggregator", "loss", "accuracy"],
        [round_id, client_id, aggregator_id, loss, accuracy],
    )