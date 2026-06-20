import json
from typing import Dict, List, Optional
from web3 import Web3
from config import GANACHE_URL, GANACHE_TIMEOUT, DEFAULT_NETWORK_ID


class DecentralizedBlockchain:
    def __init__(
        self,
        contract_json_path: str,
        network_id: str = DEFAULT_NETWORK_ID,
        account_index: int = 0
    ):
        self.w3 = Web3(Web3.HTTPProvider(
            GANACHE_URL,
            request_kwargs={"timeout": GANACHE_TIMEOUT}
        ))

        if not self.w3.is_connected():
            raise Exception("Non connesso a Ganache")

        with open(contract_json_path, "r", encoding="utf-8") as f:
            contract_json = json.load(f)

        networks = contract_json.get("networks", {})
        if network_id not in networks:
            network_id = next(iter(networks.keys()))

        address = networks[network_id]["address"]
        print(f"[Blockchain] Using network_id={network_id}, address={address}")

        self.contract = self.w3.eth.contract(
            address=address,
            abi=contract_json["abi"]
        )
        self.contract_address = address

        self.account = self.w3.eth.accounts[account_index]
        self.w3.eth.default_account = self.account

    def _wait(self, tx):
        return self.w3.eth.wait_for_transaction_receipt(tx)

    def get_current_phase(self) -> int:
        return self.contract.functions.getCurrentPhase().call()

    def get_round_info(self) -> Dict:
        info = self.contract.functions.getRoundInfo().call()
        return {
            "round_id": info[0],
            "phase": info[1],
            "deadline": info[2],
            "num_submissions": info[3],
            "aggregator_id": info[4]
        }

    def start_new_round(self):
        return self._wait(self.contract.functions.startNewRound().transact())

    def advance_to_submission(self):
        return self._wait(self.contract.functions.advanceToSubmissionPhase().transact())

    def submit_model(self, model_hash: bytes, ipfs_cid: str, num_examples: int, loss: int, acc: int):
        tx = self.contract.functions.submitModel(
            model_hash, ipfs_cid, num_examples, loss, acc
        ).transact()
        return self._wait(tx)

    def get_submission(self, round_id: int, client_id: int) -> Dict:
        sub = self.contract.functions.getSubmission(round_id, client_id).call()
        return {
            "model_hash": sub[0],
            "ipfs_cid": sub[1],
            "num_examples": sub[2],
            "submitted": sub[3],
            "loss": sub[4],
            "accuracy": sub[5]
        }

    def select_aggregator(self):
        return self._wait(self.contract.functions.selectAggregator().transact())

    def submit_aggregation(self, global_hash: bytes, ipfs_cid: str):
        return self._wait(self.contract.functions.submitAggregation(global_hash, ipfs_cid).transact())

    def validate_aggregation(self, approved: bool, acc: int, loss: int):
        return self._wait(self.contract.functions.validateAggregation(approved, acc, loss).transact())

    def finalize_round(self):
        return self._wait(self.contract.functions.finalizeRound().transact())

    def penalize_client(self, client_id: int, factor: int):
        return self._wait(self.contract.functions.penalizeClient(client_id, factor).transact())

    def reward_client(self, client_id: int, bonus: int):
        return self._wait(self.contract.functions.rewardClient(client_id, bonus).transact())

    def register_client(self, client_id: int, wallet: str):
        return self._wait(self.contract.functions.registerClient(client_id, wallet).transact())

    def get_client_id_by_wallet(self) -> Optional[int]:
        cid, found = self.contract.functions.getClientIdByWallet(self.account).call()
        return cid if found else None

    def get_client(self, client_id: int) -> Dict:
        c = self.contract.functions.clients(client_id).call()
        return {
            "total_score": c[0],
            "num_updates": c[1],
            "reward": c[2],
            "wallet": c[3],
            "registered": c[4],
            "trust": c[5],
            "is_active": c[6]
        }

    def get_active_clients(self) -> List[int]:
        count = self.contract.functions.clientCount().call()
        active = []
        for i in range(count):
            try:
                cid = self.contract.functions.activeClientIds(i).call()
                client = self.get_client(cid)
                if client["is_active"]:
                    active.append(cid)
            except Exception as e:
                print(f"[Blockchain] Errore lettura activeClientIds({i}): {e}")
        return active
