import os
import time
import csv
from typing import Dict, List, Tuple, Optional

import torch
import numpy as np

from task import Net, load_data, get_weights, set_weights, train, test
from blockchain.blockchain_interface import DecentralizedBlockchain
from storage.ipfs_interface import IPFSInterface
from aggregation.metrics import (
    is_finite_model,
    model_distance,
    coordinate_wise_median,
    cosine_similarity as weights_cosine_similarity,
    mad_threshold,
)
from config import (
    DISTANCE_MAD_K,
    COSINE_MAD_K,
    COSINE_FALLBACK_THRESHOLD,
    MIN_DISTANCE_THRESHOLD,
    VALIDATION_DISTANCE_FALLBACK,
    ACCURACY_DROP_FALLBACK,
    ACCURACY_MAD_K
)
from utils.logging_utils import log_aggregation_decision,  log_trust_reward, log_metric, result_path
from utils.state_manager import save_state, load_state

class DecentralizedClient:

    def __init__(
        self,
        client_id: int,
        num_clients: int,
        contract_json_path: str,
        malicious: bool = False
    ):
        self.client_id = client_id
        self.malicious = malicious
        self.max_rounds = None

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = Net().to(self.device)

        self.trainloader, self.testloader = load_data(
            partition_id=client_id,
            num_partitions=num_clients
        )

        self.bc = DecentralizedBlockchain(
            contract_json_path,
            account_index=client_id
        )
        self.ipfs = IPFSInterface()

        self.running = False
        self.current_round = 0
        self.last_seen_round = -1
        self._last_losses = {}

        self._dist_history: List[float] = []

        self._register()
        self._load_state()

        print(f"[Client {client_id}] Inizializzato | Malicious={malicious}")

    # registration

    def _register(self):
        try:
            client_info = self.bc.get_client(self.client_id)
            if client_info["registered"]:
                print(f"[Client {self.client_id}] Già registrato")
                return
        except:
            pass

        wallet = self.bc.account
        self.bc.register_client(self.client_id, wallet)
        print(f"[Client {self.client_id}] Registrato con wallet {wallet}")

    # state persistence

    def _save_state(self):
        state = {
            "last_seen_round": self.last_seen_round,
            "contract_address": self.bc.contract_address,
            "last_global_acc": getattr(self, "_last_global_acc", None),
            "last_global_weights": [
                w.tolist() for w in self._last_global_weights
            ] if hasattr(self, "_last_global_weights") else None,
            "dist_history": self._dist_history
        }
        save_state(self.client_id, state)
        print(f"[Client {self.client_id}] Stato salvato (round={self.last_seen_round})")

    def _load_state(self):
        state = load_state(self.client_id)
        if state is None:
            print(f"[Client {self.client_id}] Nessuno stato precedente trovato, parto da zero")
            return

        # Invalida stato se il contratto è cambiato
        saved_contract = state.get("contract_address")
        if saved_contract and saved_contract != self.bc.contract_address:
            print(f"[Client {self.client_id}] Contratto cambiato ({saved_contract[:10]}... → "
                  f"{self.bc.contract_address[:10]}...) → stato precedente invalidato")
            return

        self.last_seen_round = state.get("last_seen_round", -1)

        if state.get("last_global_acc") is not None:
            self._last_global_acc = state["last_global_acc"]

        if state.get("last_global_weights") is not None:
            self._last_global_weights = [
                np.array(w) for w in state["last_global_weights"]
            ]

        if state.get("dist_history"):
            self._dist_history = state["dist_history"]

        print(f"[Client {self.client_id}] Stato caricato: "
              f"ultimo round visto = {self.last_seen_round} | "
              f"dist_history len = {len(self._dist_history)}")

    def _load_historical_metrics(self) -> Dict[str, List[float]]:
        filename = result_path(
            f"metrics_client_{self.client_id}.csv"
        )
        if not os.path.exists(filename):
            return {"accuracies": [], "losses": []}

        accuracies, losses = [], []

        try:
            with open(filename, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    try:
                        losses.append(float(row["loss"]))
                        accuracies.append(float(row["accuracy"]))
                    except (ValueError, KeyError):
                        pass
        except Exception as e:
            print(f"[Client {self.client_id}] Errore lettura CSV: {e}")

        return {"accuracies": accuracies, "losses": losses}

    # TRAINING

    def local_train(self, epochs: int = 3) -> Tuple[List[np.ndarray], float, float, int]:

        round_id = self.bc.get_round_info()["round_id"]

        # client malevolo attacca solo nei round dispari
        intermittent_attack = self.malicious and (round_id % 2 == 1)

        if intermittent_attack:
            print(f"[ATTACK] Client {self.client_id} genera pesi malevoli nel round {round_id}!")
            poisoned = []
            for param in self.model.parameters():
                noise = torch.randn_like(param) * 5.0
                poisoned.append((param + noise).detach().cpu().numpy())
            return poisoned, 999.0, 0.0, len(self.trainloader.dataset)

        train_loss = train(
            self.model,
            self.trainloader,
            epochs=epochs,
            device=self.device
        )

        weights = get_weights(self.model)
        num_examples = len(self.trainloader.dataset)
        loss, acc = test(self.model, self.testloader, self.device)

        print(f"[Client {self.client_id}] train_loss={train_loss:.4f} | "
            f"test_loss={loss:.4f} | acc={acc:.4f}")

        self._last_losses[self.client_id] = loss
        return weights, loss, acc, num_examples

    def evaluate_model(self, weights: List[np.ndarray]) -> Tuple[float, float]:
        set_weights(self.model, weights)
        loss, accuracy = test(self.model, self.testloader, self.device)
        return loss, accuracy

    def _log_trust_reward_history(self, round_id: int):
        active_clients = self.bc.get_active_clients()

        for cid in active_clients:
            info = self.bc.get_client(cid)

            log_trust_reward(
                round_id,
                cid,
                info["trust"],
                info["reward"],
                info["num_updates"],
            )

        print(f"[Client {self.client_id}] Trust/reward history salvato per round {round_id}")

    def _evaluate_global_model(self, cid: str, round_id: int, aggregator_id: int):
        weights = self.ipfs.retrieve_weights(cid)
        loss, acc = self.evaluate_model(weights)

        print("\n================ GLOBAL MODEL EVAL =================")
        print(f"Round: {round_id}")
        print(f"Client: {self.client_id}")
        print(f"Aggregator: {aggregator_id}")
        print(f"Loss: {loss:.4f}")
        print(f"Accuracy: {acc:.4f}")
        print("==================================================\n")

        log_metric(
            round_id,
            self.client_id,
            aggregator_id,
            loss,
            acc,
        )

        self._last_global_acc = acc
        self._last_global_weights = weights
        self._save_state()

    # AGGREGATION

    def cosine_similarity(self, w1: List[np.ndarray], w2: List[np.ndarray]) -> float:
        return weights_cosine_similarity(w1, w2)

    def aggregate_models(
        self,
        submissions: List[Tuple[int, List[np.ndarray], int, int, int]]
    ) -> Tuple[List[np.ndarray], Dict[int, float], float, set[int]]:

        print("\n[Aggregator] ===== ROBUST AGGREGATION =====")

        if not submissions:
            raise ValueError("No submissions to aggregate")

        models = [weights for _, weights, _, _, _ in submissions]
        num_layers = len(models[0])

        reference = coordinate_wise_median(models)

        distances = [model_distance(model, reference) for model in models]
        distances_by_client = {
            submissions[i][0]: float(distances[i])
            for i in range(len(submissions))
        }

        dist_threshold = mad_threshold(
            distances,
            k=DISTANCE_MAD_K,
            direction="upper"
        )

        median_dist = float(np.median(distances))
        relative_threshold = median_dist * 2.5

        if dist_threshold is None:
            dist_threshold = median_dist * 3.0 if median_dist > 0 else 50.0
            dist_threshold = max(float(dist_threshold), relative_threshold, MIN_DISTANCE_THRESHOLD)
            print("[DEBUG] L2 threshold: fallback median-based")
        else:
            dist_threshold = max(float(dist_threshold), relative_threshold, MIN_DISTANCE_THRESHOLD)
            print("[DEBUG] L2 threshold: MAD-based")

        threshold = float(dist_threshold)

        print(f"[DEBUG] distances={[f'{d:.1f}' for d in distances]}")
        print(f"[DEBUG] threshold={threshold:.4f}")

        similarities = [
            self.cosine_similarity(model, reference)
            for model in models
        ]

        sim_threshold = mad_threshold(
            similarities,
            k=COSINE_MAD_K,
            direction="lower"
        )

        if sim_threshold is None:
            sim_threshold = COSINE_FALLBACK_THRESHOLD
            print("[DEBUG] cosine threshold: fallback fixed")
        else:
            print("[DEBUG] cosine threshold: MAD-based")

        sim_threshold = max(-1.0, min(float(sim_threshold), 0.95))

        print(f"[DEBUG] similarities={[f'{s:.3f}' for s in similarities]}")
        print(f"[DEBUG] sim_threshold={sim_threshold:.4f}")

        filtered_submissions = []
        debug_round_id = self.bc.get_round_info()["round_id"]

        for i, (cid, weights, num_examples, loss, acc) in enumerate(submissions):
            distance = distances[i]
            similarity = similarities[i]

            if distance > threshold:
                print(
                    f"[SECURITY] Client {cid} OUTLIER "
                    f"(dist={distance:.1f} > {threshold:.1f}) → penalizzazione!"
                )
                log_aggregation_decision(
                    debug_round_id, cid, distance, threshold, similarity,
                    sim_threshold, "REJECT", "distance_outlier"
                )
                try:
                    self.bc.penalize_client(cid, 15)
                except Exception as exc:
                    print(f"[ERROR] penalize failed: {exc}")
                continue

            if similarity < sim_threshold:
                print(
                    f"[SECURITY] Client {cid} LOW SIMILARITY "
                    f"({similarity:.3f} < {sim_threshold:.3f}) → scartato"
                )
                log_aggregation_decision(
                    debug_round_id, cid, distance, threshold, similarity,
                    sim_threshold, "REJECT", "low_cosine_similarity"
                )
                try:
                    self.bc.penalize_client(cid, 20)
                except Exception as exc:
                    print(f"[ERROR] penalize failed: {exc}")
                continue

            real_loss = loss / 1000.0 if loss is not None else None
            if real_loss is not None and real_loss > 10:
                print(
                    f"[SECURITY] Client {cid} loss gravemente anomala "
                    f"({real_loss:.4f}) → scartato"
                )
                log_aggregation_decision(
                    debug_round_id, cid, distance, threshold, similarity,
                    sim_threshold, "REJECT", "abnormal_loss"
                )
                try:
                    self.bc.penalize_client(cid, 10)
                except Exception as exc:
                    print(f"[ERROR] penalize failed: {exc}")
                continue

            if distance < threshold * 0.4:
                print(
                    f"[BONUS] Client {cid} vicino al consenso "
                    f"(dist={distance:.1f}) → bonus trust"
                )
                try:
                    self.bc.reward_client(cid, 5)
                except Exception as exc:
                    print(f"[ERROR] bonus failed: {exc}")

            log_aggregation_decision(
                debug_round_id, cid, distance, threshold, similarity,
                sim_threshold, "ACCEPT", "passed_filters"
            )
            filtered_submissions.append(
                (cid, weights, num_examples, loss, acc, similarity)
            )

        if not filtered_submissions:
            print(
                "[Aggregator] Tutti filtrati → fallback mediana coordinata; "
                "tutti i Contribution Score saranno zero"
            )
            return reference, distances_by_client, threshold, set()

        weighted_weights = []
        total_weight = 0.0
        accepted_client_ids: set[int] = set()

        for cid, weights, num_examples, loss, acc, similarity in filtered_submissions:
            client_info = self.bc.get_client(cid)
            base_trust = client_info["trust"] / 100.0
            effective_trust = max(base_trust, 0.10)

            weight = (effective_trust ** 2) * num_examples

            print(
                f"[Aggregator] Client {cid} trust={base_trust:.3f} "
                f"eff={effective_trust:.3f} samples={num_examples} "
                f"weight={weight:.2f}"
            )

            if weight <= 0:
                continue

            weighted_weights.append((weights, weight))
            total_weight += weight
            accepted_client_ids.add(cid)

        if total_weight <= 0:
            print(
                "[Aggregator] Nessun peso valido → fallback mediana coordinata; "
                "tutti i Contribution Score saranno zero"
            )
            return reference, distances_by_client, threshold, set()

        aggregated = []
        for layer_index in range(num_layers):
            layer_sum = sum(
                client_weight * client_weights[layer_index]
                for client_weights, client_weight in weighted_weights
            )
            aggregated.append(layer_sum / total_weight)

        return aggregated, distances_by_client, threshold, accepted_client_ids

    # MAIN LOOP

    def run(self, max_rounds: int = 10):
        self.running = True
        self.max_rounds = max_rounds

        while self.running:
            try:
                self._process_round()
            except Exception as e:
                print(f"[Client {self.client_id}] Errore: {e}")
                time.sleep(5)

        print(f"[Client {self.client_id}] Terminato")

    def _process_round(self):

        round_info = self.bc.get_round_info()
        phase = round_info["phase"]
        round_id = round_info["round_id"]

        if self.max_rounds is not None and round_id > self.max_rounds:
            print(f"[Client {self.client_id}] Raggiunto limite round "
                  f"({self.max_rounds}) → STOP")
            self.running = False
            return

        if round_id != self.last_seen_round:
            print(f"\n===== NEW ROUND {round_id} =====")
            self.last_seen_round = round_id

            for attr in ["_trained_this_round", "_pending_weights",
                         "_voted_this_round", "_evaluated_this_round", "_logged_trust_reward_this_round"]:
                if hasattr(self, attr):
                    delattr(self, attr)

        print(f"[Client {self.client_id}] Phase: {phase} | Round: {round_id}")

        # PHASE 0: IDLE
        if phase == 0:
            active_clients = self.bc.get_active_clients()
            if len(active_clients) < 2:
                print(f"[Client {self.client_id}] Attendo altri client...")
                time.sleep(2)
                return
            if min(active_clients) == self.client_id:
                try:
                    print(f"[Client {self.client_id}] Avvio nuovo round")
                    self.bc.start_new_round()
                except:
                    pass
            return

        # PHASE 1: TRAINING
        if phase == 1:
            if not hasattr(self, "_trained_this_round"):
                print(f"[Client {self.client_id}] Training locale...")
                weights, loss, acc, num_examples = self.local_train()
                self._pending_weights = weights
                self._pending_num_examples = num_examples
                self._pending_loss = loss
                self._pending_acc = acc
                self._trained_this_round = True

            self._wait_for_deadline(round_info["deadline"], expected_phase=1)

            active_clients = self.bc.get_active_clients()
            leader = sorted(active_clients)[round_id % len(active_clients)]
            if self.client_id == leader:
                try:
                    self.bc.advance_to_submission()
                    print(f"[Client {self.client_id}] Ha avanzato la fase")
                except Exception as e:
                    print(f"[Client {self.client_id}] Advance failed: {e}")
            return

        # PHASE 2: SUBMISSION
        if phase == 2:
            if hasattr(self, "_pending_weights"):
                ipfs_cid = self.ipfs.store_weights(self._pending_weights)
                model_hash = self.ipfs.compute_hash(self._pending_weights)

                print(f"[Client {self.client_id}] Invio modello (CID: {ipfs_cid[:16]}...)")

                try:
                    self.bc.submit_model(
                        model_hash,
                        ipfs_cid,
                        self._pending_num_examples,
                        int(self._pending_loss * 1000),
                        int(self._pending_acc * 100)
                    )
                except Exception as e:
                    print(f"[Client {self.client_id}] Submit error: {e}")

                del self._pending_weights

            self._wait_for_deadline(round_info["deadline"], expected_phase=2)

            active_clients = self.bc.get_active_clients()
            leader = sorted(active_clients)[round_id % len(active_clients)]
            if self.client_id == leader:
                try:
                    print(f"[Client {self.client_id}] Seleziono aggregatore...")
                    self.bc.select_aggregator()
                except Exception as e:
                    print(f"[Client {self.client_id}] Select aggregator failed: {e}")
            return

        # PHASE 3: AGGREGATION
        if phase == 3:
            round_info = self.bc.get_round_info()
            if round_info["aggregator_id"] == self.client_id:
                print(f"[Client {self.client_id}] Sono l'aggregatore!")
                self._perform_aggregation(round_info["round_id"])
            else:
                print(f"[Client {self.client_id}] Attendo aggregazione...")
                self._wait_for_deadline(round_info["deadline"], expected_phase=3)
            return

        # PHASE 4: VALIDATION
        if phase == 4:
            round_info = self.bc.get_round_info()

            if round_info["aggregator_id"] != self.client_id:
                self._validate_and_vote(round_info["round_id"])

            self._wait_for_deadline(round_info["deadline"], expected_phase=4)

            active_clients = self.bc.get_active_clients()
            leader = sorted(active_clients)[round_id % len(active_clients)]
            if self.client_id == leader:
                try:
                    print(f"[Client {self.client_id}] Finalizing round...")
                    self.bc.finalize_round()
                except Exception as e:
                    print(f"[Client {self.client_id}] finalize error: {e}")
            return

        # PHASE 5: COMPLETE
        if phase == 5:
            print(f"[Client {self.client_id}] Round {round_id} completato")

            if self.client_id == 0 and not hasattr(self, "_logged_trust_reward_this_round"):
                self._log_trust_reward_history(round_id)
                self._logged_trust_reward_this_round = True

            if not hasattr(self, "_evaluated_this_round"):
                global_cid = self.bc.contract.functions.getGlobalModelCID(round_id).call()
                if global_cid:
                    print("\n================ GLOBAL MODEL FETCH =================")
                    print(f"[Client {self.client_id}] Round: {round_id} | CID: {global_cid}")
                    print("===================================================")
                    self._evaluate_global_model(global_cid,  round_id, round_info["aggregator_id"])
                else:
                    print(f"[Client {self.client_id}] Global CID non disponibile")
                self._evaluated_this_round = True

            if (
                self.max_rounds is not None
                and round_id >= self.max_rounds
            ):
                print(
                    f"[Client {self.client_id}] Completati "
                    f"{self.max_rounds} round → STOP"
                )

                self.running = False
                return
            active_clients = self.bc.get_active_clients()
            leader = sorted(active_clients)[round_id % len(active_clients)]
            if self.client_id == leader:
                try:
                    print(f"[Client {self.client_id}] Avvio nuovo round")
                    self.bc.start_new_round()
                except Exception as e:
                    print(f"[Client {self.client_id}] startNewRound failed: {e}")
            time.sleep(3)
            return

    def _perform_aggregation(self, round_id: int):
        print("\n================ AGGREGATION =================")
        print(f"[Aggregator {self.client_id}] Round {round_id}")

        submissions = []
        active_clients = self.bc.get_active_clients()

        for cid in active_clients:
            sub = self.bc.get_submission(round_id, cid)
            if not sub["submitted"]:
                continue

            try:
                weights = self.ipfs.retrieve_weights(sub["ipfs_cid"])

                if not is_finite_model(weights):
                    print(f"[SECURITY] Client {cid} invalid weights → scartato")
                    try:
                        self.bc.penalize_client(cid, 10)
                    except Exception as exc:
                        print(f"[ERROR] penalize failed: {exc}")
                    continue

                submissions.append((
                    cid,
                    weights,
                    sub["num_examples"],
                    sub["loss"],
                    sub["accuracy"]
                ))
            except Exception as exc:
                print(f"[Aggregator] Errore recupero {cid}: {exc}")

        print(f"[Aggregator] Aggregando {len(submissions)} modelli...")

        if not submissions:
            print("[Aggregator] Nessuna submission valida: aggregazione annullata")
            return

        (
            global_weights,
            reference_distances,
            contribution_threshold,
            accepted_client_ids
        ) = self.aggregate_models(submissions)

        print("\n[Aggregator] Calcolo contributi finali:")
        safe_threshold = max(float(contribution_threshold), 1e-8)

        for cid, weights, num_examples, loss, acc in submissions:
            reference_distance = reference_distances.get(cid)

            if reference_distance is None:
                contribution = 0
                status = "MISSING_DISTANCE"
            elif cid not in accepted_client_ids:
                contribution = 0
                status = "REJECTED"
            else:
                normalized_distance = min(
                    reference_distance / safe_threshold,
                    1.0
                )
                contribution = round(
                    100.0 * (1.0 - 0.5 * normalized_distance)
                )
                contribution = max(0, min(100, contribution))
                status = "ACCEPTED"

            distance_text = (
                f"{reference_distance:.4f}"
                if reference_distance is not None
                else "N/A"
            )

            print(
                f" - Client {cid}: dist_ref={distance_text} | "
                f"threshold={safe_threshold:.4f} | "
                f"status={status} | contrib={contribution}"
            )

            try:
                tx_hash = self.bc.contract.functions.setContribution(
                    round_id, cid, contribution
                ).transact({"from": self.bc.account})
                self.bc.w3.eth.wait_for_transaction_receipt(tx_hash)
            except Exception as exc:
                print(
                    f"[ERROR] contribution set failed per client {cid}: {exc}"
                )

        global_cid = self.ipfs.store_weights(global_weights)
        global_hash = self.ipfs.compute_hash(global_weights)

        print(f"[Aggregator] GLOBAL CID: {global_cid}")
        print(f"[Aggregator] GLOBAL HASH: {global_hash.hex()[:16]}...")

        self.bc.submit_aggregation(global_hash, global_cid)
        print(
            f"[Aggregator] Aggregazione inviata "
            f"(CID: {global_cid[:16]}...)"
        )

        print("\n[Aggregator] Dettaglio trust client:")
        for cid, weights, num_examples, loss, acc in submissions:
            trust = self.bc.get_client(cid)["trust"]
            print(
                f" - Client {cid}: samples={num_examples}, trust={trust}, "
                f"included={cid in accepted_client_ids}"
            )

    def _validate_and_vote(self, round_id: int):
        try:
            if hasattr(self, "_voted_this_round"):
                return

            global_cid = self.bc.contract.functions.getGlobalModelCID(round_id).call()
            global_weights = self.ipfs.retrieve_weights(global_cid)

            expected_hash = self.bc.contract.functions.getGlobalModelHash(round_id).call()
            actual_hash = self.ipfs.compute_hash(global_weights)

            if expected_hash != actual_hash:
                print(f"[Client {self.client_id}] HASH MISMATCH!")
                self.bc.validate_aggregation(False, 0, 0)
                self._voted_this_round = True
                return

            if not is_finite_model(global_weights):
                print(f"[Client {self.client_id}] Global model invalid (non-finite)")
                self.bc.validate_aggregation(False, 0, 0)
                self._voted_this_round = True
                return

            loss, acc = self.evaluate_model(global_weights)
            print(f"[Client {self.client_id}] acc={acc:.4f} loss={loss:.4f}")

            approved = True

            if loss > 10:
                print(f"[SECURITY] Loss gravemente anomala: {loss:.4f}")
                approved = False

            if hasattr(self, "_last_global_weights"):
                dist = model_distance(global_weights, self._last_global_weights)
                self._dist_history.append(dist)

                dist_threshold = mad_threshold(
                    self._dist_history[:-1],
                    k=DISTANCE_MAD_K,
                    direction="upper"
                )

                if dist_threshold is None:
                    dist_threshold = VALIDATION_DISTANCE_FALLBACK
                    print(f"[Client {self.client_id}] dist={dist:.4f} | "
                          f"threshold=100.0 (fallback, storia insufficiente)")
                else:
                    print(f"[Client {self.client_id}] dist={dist:.4f} | "
                          f"MAD threshold={dist_threshold:.4f}")

                if dist > dist_threshold:
                    print(f"[SECURITY] Modello troppo distante dal precedente "
                          f"(dist={dist:.4f} > threshold={dist_threshold:.4f})")
                    approved = False

            history = self._load_historical_metrics()

            if len(history["accuracies"]) >= 3:
                acc_threshold = mad_threshold(
                    history["accuracies"],
                    k=ACCURACY_MAD_K,
                    direction="lower"
                )
                print(f"[Client {self.client_id}] acc={acc:.4f} | "
                      f"MAD acc_threshold={acc_threshold:.4f}")
                if acc_threshold is not None and acc < acc_threshold:
                    print(f"[SECURITY] Accuracy sotto soglia MAD "
                          f"(acc={acc:.4f} < threshold={acc_threshold:.4f})")
                    approved = False
            elif hasattr(self, "_last_global_acc"):
                improvement = acc - self._last_global_acc
                print(f"[Client {self.client_id}] Δacc={improvement:.4f} | "
                      f"threshold=-0.05 (fallback, storia insufficiente)")
                if improvement < ACCURACY_DROP_FALLBACK:
                    print("[SECURITY] Accuracy drop grave (>5%) [fallback]")
                    approved = False

            self._last_global_acc = acc
            self._last_global_weights = global_weights
            self._save_state()

            print(f"[Client {self.client_id}] Vote: {'YES' if approved else 'NO'}")

            acc_scaled = int(acc * 100)
            loss_scaled = int(loss * 1000)
            self.bc.validate_aggregation(approved, acc_scaled, loss_scaled)
            self._voted_this_round = True

        except Exception as e:
            print(f"[Client {self.client_id}] Validation error: {e}")

    def _wait_for_deadline(self, deadline: int, expected_phase: int):
        while True:
            round_info = self.bc.get_round_info()
            if round_info["phase"] != expected_phase:
                break

            block = self.bc.w3.eth.get_block('latest')
            current_time = block.timestamp

            if current_time == 0 or abs(current_time - deadline) > 1000:
                current_time = int(time.time())

            if current_time >= deadline:
                break

            remaining = deadline - current_time
            print(f"[Client {self.client_id}] Attendo {remaining}s...")

            try:
                self.bc.w3.eth.send_transaction({
                    "from": self.bc.account,
                    "to": self.bc.account,
                    "value": 0
                })
            except:
                pass

            time.sleep(2)

    def stop(self):
        self.running = False