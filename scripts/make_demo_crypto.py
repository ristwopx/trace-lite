from pathlib import Path
from core.crypto_module import make_demo_bridge_csv, make_demo_crypto_csv

if __name__ == "__main__":
    Path("data/crypto_demo.csv").write_bytes(make_demo_crypto_csv())
    Path("data/bridge_links_demo.csv").write_bytes(make_demo_bridge_csv())
    print("Готово: data/crypto_demo.csv, data/bridge_links_demo.csv")
