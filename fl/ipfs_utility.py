import torch
import requests

IPFS_API = "http://127.0.0.1:5001/api/v0"
IPFS_GATEWAY = "http://127.0.0.1:8080/ipfs"


def upload_model_to_ipfs(model, filename="temp_model.pt"):
    # Salva modello temporaneamente
    torch.save(model.state_dict(), filename)

    with open(filename, "rb") as f:
        response = requests.post(
            f"{IPFS_API}/add",
            files={"file": f}
        )

    cid = response.json()["Hash"]
    return cid


def download_model_from_ipfs(cid, model, filename="downloaded_model.pt"):
    download_url = f"{IPFS_GATEWAY}/{cid}"
    response = requests.get(download_url)

    with open(filename, "wb") as f:
        f.write(response.content)

    model.load_state_dict(torch.load(filename))
    return model