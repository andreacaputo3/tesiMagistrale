from web3 import Web3
import json

CONTRACT_JSON_PATH = "../blockchain/build/contracts/DecentralizedFL.json"

def main():
    w3 = Web3(Web3.HTTPProvider("http://127.0.0.1:7545"))

    with open(CONTRACT_JSON_PATH, encoding="utf-8") as f:
        contract_json = json.load(f)

    network_id = list(contract_json["networks"].keys())[0]
    address = contract_json["networks"][network_id]["address"]

    contract = w3.eth.contract(
        address=address,
        abi=contract_json["abi"]
    )

    print("\n=== CLIENT DATA ON CHAIN ===\n")

    client_count = contract.functions.clientCount().call()

    for client_id in range(client_count):

        c = contract.functions.clients(client_id).call()

        totalScore = c[0]
        numUpdates = c[1]
        reward = c[2]
        wallet = c[3]
        registered = c[4]
        trust = c[5]
        isActive = c[6]

        if not registered:
            continue

        round_id = contract.functions.getRoundInfo().call()[0]
        cid = contract.functions.getGlobalModelCID(round_id).call()

        print(f"\nRound corrente: {round_id}")
        print(f"Global CID: {cid}")
        print(f"Client ID: {client_id}")
        print(f"  Wallet: {wallet}")
        print(f"  Active: {isActive}")
        print(f"  Trust: {trust}")
        print(f"  Total Score: {totalScore}")
        print(f"  Updates: {numUpdates}")
        print(f"  Reward: {reward}")
        print("-" * 40)

if __name__ == "__main__":
    main()