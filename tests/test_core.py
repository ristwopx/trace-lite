import io
import pandas as pd
import pytest
from core.io import load_csv
from core.scoring import score_all

tx, accounts = score_all(load_csv("data/transactions.csv"))
score = dict(zip(tx.transaction_id, tx.risk_score))

def test_results_match():
    saved = pd.read_csv("results.csv")
    assert list(saved.columns) == ["transaction_id", "risk_score"]
    assert len(saved) == 1000 and dict(saved.values.tolist()) == score

def test_scenarios_and_traps():
    assert score["T000552"] >= 70                       # транзитная цепочка
    assert score["T000148"] >= 70                       # дробление
    assert tx[tx.sender_account == "ACC0094"].risk_score.max() < 40   # выплаты

@pytest.mark.parametrize("data", [b"", b"a,b\n1,2", b"\x00\xff\x00"])
def test_broken_files(data):
    with pytest.raises(ValueError):
        load_csv(io.BytesIO(data))
