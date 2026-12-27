from core.io import load_csv
from core.scoring import score_all

if __name__ == "__main__":
    tx, _ = score_all(load_csv("data/transactions.csv"))
    tx.sort_values("transaction_id")[["transaction_id", "risk_score"]].to_csv("results.csv", index=False)
    print(tx.risk_level.value_counts().to_string())
