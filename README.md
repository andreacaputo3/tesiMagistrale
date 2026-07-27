# Decentralized Federated Learning with Blockchain-Based Reputation and Incentive Mechanisms

Il sistema sostituisce il tradizionale server centrale con uno smart contract che coordina le diverse fasi del protocollo federato, mentre IPFS viene utilizzato per la memorizzazione distribuita dei modelli. Presente inoltre un sistema reputazionale basato su trust, meccanismi di incentivazione economica tramite token ERC-20 e strategie di aggregazione robuste per mitigare l'impatto di partecipanti malevoli.

## Descrizione dei moduli

### main.py

Entry point principale. Gestisce l'avvio dei client e il parsing degli argomenti da linea di comando.

### client.py

Responsabile dell'orchestrazione del protocollo federato. Effettua training locale, avanza fasi, submission dei modelli, aggregazione, validazione, gestione della reputazione.

### blockchain_interface.py

Wrapper Web3 per l'interazione con lo smart contract.

### ipfs_interface.py

Gestione della memorizzazione e del recupero dei modelli tramite IPFS.

### metrics.py

Implementa le primitive utilizzate dall'aggregazione robusta:

* distanza L2;
* cosine similarity;
* mediana coordinata;
* soglie MAD.

### logging_utils.py

Gestione centralizzata dei file CSV utilizzati per l'analisi sperimentale.

### state_manager.py

Persistenza dello stato locale dei client.

## Requisiti

- Python 3.11
- Ganache
- Truffle
- Node.js
- IPFS Desktop

## Installazione

## 0. Clonazione repository

git clone https://github.com/andreacaputo3/tesiMagistrale.git
cd tesiMagistrale

### 1. Creazione ambiente virtuale

py -3.11 -m venv venv
.\venv\Scripts\activate 

in macOS linux:
python3.11 -m venv venv
source venv/bin/activate

pip install -r requirements.txt

cd blockchain
npm install
cd ..

### 2. Avvio Ganache

Verificare che Ganache sia attivo nella versione desktop o su: http://127.0.0.1:7545

### 3. Deploy degli smart contract

cd blockchain

truffle compile
truffle migrate --reset

cd ..

### 4. Avvio IPFS

Avviare la versione desktop o in un terminale separato:

ipfs daemon

Verificare che siano attivi:
API:     http://127.0.0.1:5001/api/v0
Gateway: http://127.0.0.1:8080/ipfs

## Esecuzione

Aprire tre terminali distinti.

### Client 0

.\venv\Scripts\activate
cd fl
python main.py --cid 0 --num_clients 3 --max_rounds 10

### Client 1

.\venv\Scripts\activate
cd fl
python main.py --cid 1 --num_clients 3 --max_rounds 10

### Client 2 (malevolo)

.\venv\Scripts\activate
cd fl
python main.py --cid 2 --num_clients 3 --malicious --max_rounds 10

## Output generati

Durante l'esecuzione genera automaticamente nella cartella results:

metrics_client_0.csv
metrics_client_1.csv
metrics_client_2.csv
trust_reward_history.csv
aggregation_debug_history.csv

state_client_0.json
state_client_1.json
state_client_2.json

### metrics_client_X.csv

Contiene accuracy e loss del modello globale per ciascun round.

### trust_reward_history.csv

Memorizza l'evoluzione di trust, reward e numero di aggiornamenti dei client.

### aggregation_debug_history.csv

Questo file è utilizzato nell'analisi sperimentale per giustificare le euristiche basate su distanza L2, cosine similarity e MAD.
