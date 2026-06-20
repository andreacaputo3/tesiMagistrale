import os
import pandas as pd
import matplotlib.pyplot as plt

CSV_PATH = os.path.join("results", "trust_reward_history.csv")
OUTPUT_DIR = os.path.join("results", "plots")

os.makedirs(OUTPUT_DIR, exist_ok=True)

if not os.path.exists(CSV_PATH):
    raise FileNotFoundError(
        f"File {CSV_PATH} non trovato. "
        "Prima esegui i client e assicurati che venga generato trust_reward_history.csv"
    )

df = pd.read_csv(CSV_PATH)

df = df[df["round"] != "round"]

# Converte le colonne numeriche
df["round"] = df["round"].astype(int)
df["client"] = df["client"].astype(int)
df["trust"] = df["trust"].astype(int)
df["reward"] = df["reward"].astype(int)
df["updates"] = df["updates"].astype(int)

required_columns = {"round", "client", "trust", "reward", "updates"}
missing = required_columns - set(df.columns)

if missing:
    raise ValueError(f"Colonne mancanti nel CSV: {missing}")

df = df.sort_values(["round", "client"])

# Rimuove duplicati nel caso più client abbiano scritto lo stesso round
df = df.drop_duplicates(
    subset=["round", "client"],
    keep="last"
)

initial_rows = []

for client_id in sorted(df["client"].unique()):
    initial_rows.append({
        "round": 0,
        "client": client_id,
        "trust": 50,
        "reward": 0,
        "updates": 0
    })

initial_df = pd.DataFrame(initial_rows)

df = pd.concat([initial_df, df], ignore_index=True)
df = df.sort_values(["round", "client"])

colors = {
    0: "tab:blue",
    1: "tab:green",
    2: "tab:red"
}

def client_label(client_id):
    if client_id == 2:
        return "Client 2 (Byzantine)"
    return f"Client {client_id}"

def client_color(client_id):
    return colors.get(client_id, "tab:gray")

def client_linestyle(client_id):
    return "--" if client_id == 2 else "-"


plt.figure(figsize=(8, 5))

for client_id in sorted(df["client"].unique()):
    client_df = df[df["client"] == client_id]

    plt.plot(
        client_df["round"],
        client_df["trust"],
        marker="o",
        linewidth=2,
        linestyle=client_linestyle(client_id),
        color=client_color(client_id),
        label=client_label(client_id)
    )

plt.xlabel("Round")
plt.ylabel("Trust")
plt.title("Andamento del trust reputazionale")
plt.ylim(0, 105)
plt.xticks(sorted(df["round"].unique()))
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

trust_path = os.path.join(OUTPUT_DIR, "trust_evolution.png")
plt.savefig(trust_path, dpi=300)
plt.close()

plt.figure(figsize=(8, 5))

for client_id in sorted(df["client"].unique()):
    client_df = df[df["client"] == client_id]

    plt.plot(
        client_df["round"],
        client_df["reward"],
        marker="o",
        linewidth=2,
        linestyle=client_linestyle(client_id),
        color=client_color(client_id),
        label=client_label(client_id)
    )

plt.xlabel("Round")
plt.ylabel("Reward cumulativo")
plt.title("Andamento delle ricompense")
plt.xticks(sorted(df["round"].unique()))
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

reward_path = os.path.join(OUTPUT_DIR, "reward_evolution.png")
plt.savefig(reward_path, dpi=300)
plt.close()


last_round = df["round"].max()
final_df = df[df["round"] == last_round].sort_values("client")

bar_colors = [client_color(cid) for cid in final_df["client"]]
bar_labels = [client_label(cid) for cid in final_df["client"]]

plt.figure(figsize=(7, 5))

plt.bar(
    bar_labels,
    final_df["trust"],
    color=bar_colors
)

plt.xlabel("Client")
plt.ylabel("Trust finale")
plt.title(f"Trust finale dei client - Round {last_round}")
plt.ylim(0, 105)
plt.grid(axis="y", alpha=0.3)
plt.xticks(rotation=15)
plt.tight_layout()

final_trust_path = os.path.join(OUTPUT_DIR, "final_trust.png")
plt.savefig(final_trust_path, dpi=300)
plt.close()

plt.figure(figsize=(7, 5))

plt.bar(
    bar_labels,
    final_df["reward"],
    color=bar_colors
)

plt.xlabel("Client")
plt.ylabel("Reward finale")
plt.title(f"Reward finale dei client - Round {last_round}")
plt.grid(axis="y", alpha=0.3)
plt.xticks(rotation=15)
plt.tight_layout()

final_reward_path = os.path.join(OUTPUT_DIR, "final_reward.png")
plt.savefig(final_reward_path, dpi=300)
plt.close()

print("Grafici generati correttamente:")
print(f"- {trust_path}")
print(f"- {reward_path}")
print(f"- {final_trust_path}")
print(f"- {final_reward_path}")