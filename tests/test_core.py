import io
import pandas as pd
import pytest
from core.graph import account_view, scheme_view
from core.io import load_csv
from core.schemes import find_schemes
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

INF = open("data/transactions.csv", "rb").read().split(b"\n")[0] + b"\nT1,2026-11-01 10:00:00,A,B,inf,web,X,1"

@pytest.mark.parametrize("data", [b"", b"a,b\n1,2", b"\x00\xff\x00", INF])
def test_broken_files(data):
    with pytest.raises(ValueError):
        load_csv(io.BytesIO(data))

def test_schemes():
    schemes = {s["id"]: s for s in find_schemes(tx)}
    chain = schemes["CHAIN-T000552"]
    assert [r["receiver_account"] for r in chain["rows"]] == ["ACC0141", "ACC0023", "ACC0150", "ACC0197", "ACC0177"]
    assert schemes["LOOP-T000755"]["accounts"] == {"ACC0188", "ACC0007", "ACC0018", "ACC0005"}
    # каждая тревога по структурному правилу попала ровно в одну схему
    ids = [r["transaction_id"] for s in schemes.values() for r in s["rows"]]
    assert len(ids) == len(set(ids)) and set(
        tx[(tx.risk_score >= 70) & tx.rules.str.contains("CHAIN|LOOP|SPLIT|STRUCT|FANIN|SERIES")].transaction_id) <= set(ids)
    for s in schemes.values():
        view = scheme_view(s, accounts)
        assert len(view["edges"]) == len(s["rows"]) and {n["id"] for n in view["nodes"]} == s["accounts"]

def test_account_view():
    view = account_view(tx, accounts, "ACC0023", hops=2, show="all")
    cols = {n["id"]: n["col"] for n in view["nodes"]}
    assert cols == {"ACC0054": -2, "ACC0141": -1, "ACC0023": 0, "ACC0150": 1, "ACC0197": 2}
    neighbours = set(tx[tx.sender_account == "ACC0188"].receiver_account) | set(tx[tx.receiver_account == "ACC0188"].sender_account)
    one = account_view(tx, accounts, "ACC0188", hops=1, show="all")
    assert {n["id"] for n in one["nodes"]} == neighbours | {"ACC0188"}

def test_every_score_has_reasons():
    for table in (tx, accounts):
        assert table.reasons.map(lambda t: 1 <= len([w for w in t.split("; ") if w.strip()]) <= 3).all()
    why = accounts.set_index("account").reasons
    assert "T000689" in why["ACC0100"]                  # получил деньги из ночной серии

@pytest.mark.parametrize("ids", [
    ["T000396", "T000397", "T000399", "T000400", "T000402"],     # дробление чуть ниже 100 000
    ["T000181", "T000386", "T000583", "T000800"],                # карта в двух городах
    ["T000277", "T000357", "T000868", "T000927"],                # сумма в десятки раз выше обычной
    ["T000452", "T000453", "T000454", "T000455", "T000456"]])    # ночная серия
def test_missed_cases_now_alert(ids):
    assert all(score[i] >= 70 for i in ids)

def test_unusual_sums_are_medium():
    """Намного выше обычной для счёта, но не из самых крупных в файле: посмотреть стоит, тревоги нет."""
    for i in ["T000315", "T000365", "T000507", "T000569", "T000753", "T000904"]:
        assert 40 <= score[i] < 70
    assert "в 35 раз выше обычной" in tx.set_index("transaction_id").reasons["T000365"]

def test_transfers_to_self_are_not_a_scheme():
    start = pd.Timestamp("2026-11-10 10:00")
    rows = [(f"X{i}", start + pd.Timedelta(minutes=10 * i), "A", "A", 49_000, "mobile", "Актобе", 400) for i in range(4)]
    own, own_accounts = score_all(pd.DataFrame(rows, columns=tx.columns[:8]))
    assert find_schemes(own) == [] and "4 перевода" in own.reasons[0]
    assert account_view(own, own_accounts, "A")["edges"] == []

def test_payouts_and_equal_collection_stay_low():
    assert tx[tx.sender_account.isin(["ACC0033", "ACC0056", "ACC0094"])].risk_score.max() < 40
    assert tx[(tx.receiver_account == "ACC0058") & (tx.amount == 5000)].risk_score.max() < 40
