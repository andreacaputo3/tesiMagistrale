import argparse
import os
from client import DecentralizedClient


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cid", type=int, required=True)
    parser.add_argument("--num_clients", type=int, default=3)
    parser.add_argument("--malicious", action="store_true")
    parser.add_argument("--max_rounds", type=int, default=5)
    parser.add_argument(
        "--contract",
        type=str,
        default=os.path.join("..", "blockchain", "build", "contracts", "DecentralizedFL.json"),
        help="Percorso al JSON Truffle del contratto DecentralizedFL",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    client = DecentralizedClient(
        client_id=args.cid,
        num_clients=args.num_clients,
        contract_json_path=args.contract,
        malicious=args.malicious,
    )
    try:
        client.run(max_rounds=args.max_rounds)
    except KeyboardInterrupt:
        client.stop()


if __name__ == "__main__":
    main()
