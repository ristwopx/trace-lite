"""Сообщества: два плотных кластера с мостом, вырожденные графы, повторяемость, независимость от скоринга."""
import json
import os
import subprocess
import sys
from itertools import combinations
import networkx as nx
import pandas as pd
import pytest
from core import communities as cm
from core.graph import bank_graph, community_view, money_steps
from core.io import load_csv
from core.schemes import find_schemes
from core.scoring import score_all

tx, accounts = score_all(load_csv("data/transactions.csv"))
alerts = tx[tx.risk_score >= 70]


def two_clusters():
    """A0-A4 и B0-B4 переводят всем внутри своей группы, мост M связан с обеими."""
    pairs = [p for g in "AB" for p in combinations([f"{g}{i}" for i in range(5)], 2)] + [("A0", "M"), ("A1", "M"), ("M", "B0")]
    g = nx.MultiDiGraph()
    for i, (a, b) in enumerate(pairs):
        g.add_edge(a, b, transaction_id=f"T{i}", amount=10_000, risk_score=0)
    return g


@pytest.mark.parametrize("method", ["louvain", "greedy"])
@pytest.mark.parametrize("weight", list(cm.WEIGHTS))
def test_two_clusters_and_bridge(method, weight):
    of, table = cm.detect_communities(two_clusters(), method, weight)
    assert len({of[f"A{i}"] for i in range(5)}) == len({of[f"B{i}"] for i in range(5)}) == 1 and of["A0"] != of["B0"]
    assert list(table.community) == [1, 2] and table.accounts.sum() == 11 and table.accounts[0] == 6
    bridges = cm.find_bridge_accounts(cm.to_undirected(two_clusters()), of)
    assert set(bridges.account) == {"M", "B0"}                       # M в своей группе, его единственный перевод наружу идёт к B0
    assert set(cm.find_bridge_accounts(cm.to_undirected(two_clusters()), {**of, "M": 3}).account) == {"M", "A0", "A1", "B0"}


def test_components():
    assert len(cm.detect_communities(two_clusters(), "components")[1]) == 1
    apart = two_clusters()
    apart.remove_node("M")
    of, table = cm.detect_communities(apart, "components")
    assert list(table.accounts) == [5, 5] and cm.find_bridge_accounts(cm.to_undirected(apart), of).empty


def test_degenerate_graphs():
    empty, single, loop = nx.MultiDiGraph(), nx.MultiDiGraph(), nx.MultiDiGraph()
    single.add_node("A")
    loop.add_edge("A", "A", amount=5)
    for g, n in ((empty, 0), (single, 1), (loop, 1)):
        for method in cm.METHODS:
            of, table = cm.detect_communities(g, method)
            assert len(of) == len(table) == n and list(table.columns) == cm.COLUMNS
            assert cm.find_bridge_accounts(cm.to_undirected(g), of).empty and cm.stability(g) == 1
            assert len(cm.summarize_communities(table, tx.iloc[:0], accounts)) == n
    with pytest.raises(ValueError):
        cm.detect_communities(empty, "магия")


def test_same_result_every_time():
    code = ("from core.io import load_csv; from core.scoring import score_all; from core.graph import bank_graph; from core.communities import *;"
            "t, _ = score_all(load_csv('data/transactions.csv')); print(sorted(detect_communities(bank_graph(t), m)[0].items()))")
    for method in ("louvain", "greedy"):
        runs = {subprocess.run([sys.executable, "-c", f"m={method!r};" + code], capture_output=True, encoding="utf-8", check=True,
                               env={**os.environ, "PYTHONHASHSEED": seed, "PYTHONIOENCODING": "utf-8"}).stdout for seed in ("1", "2")}
        assert len(runs) == 1
    mixed = bank_graph(tx.sample(frac=1, random_state=3))
    assert cm.detect_communities(mixed)[0] == cm.detect_communities(bank_graph(tx))[0]      # порядок строк в файле не важен


def test_fallback_without_louvain(monkeypatch):
    assert cm.resolve_method("louvain") == ("louvain", "")
    monkeypatch.delattr(nx.community, "louvain_communities")
    used, note = cm.resolve_method("louvain")
    assert used == "greedy" and "недоступен" in note
    assert cm.detect_communities(two_clusters())[0] == cm.detect_communities(two_clusters(), "greedy")[0]


def test_stability_shows_where_groups_are_real():
    assert cm.stability(bank_graph(alerts)) > 0.95 and cm.stability(two_clusters()) == 1
    assert cm.stability(bank_graph(tx)) < 0.5


def test_summary_matches_data_and_core_is_untouched():
    before = tx.copy(deep=True)
    of, table = cm.detect_communities(bank_graph(alerts))
    summary = cm.summarize_communities(table, alerts, accounts)
    inside = alerts[alerts.sender_account.map(of) == alerts.receiver_account.map(of)]
    assert summary.transactions.sum() == len(inside) and summary.volume.sum() == inside.amount.sum()
    assert summary.outside_transactions.sum() == 2 * (len(alerts) - len(inside)) and summary.accounts.sum() == len(of)
    assert summary.high_risk.sum() == (accounts[accounts.account.isin(of)].risk_score >= 70).sum()
    bridges = cm.find_bridge_accounts(cm.to_undirected(bank_graph(alerts)), of, find_schemes(tx)).set_index("account")
    assert bridges.schemes["ACC0188"] >= 2
    assert tx.equals(before) and dict(pd.read_csv("results.csv").values.tolist()) == dict(zip(tx.transaction_id, tx.risk_score))


@pytest.mark.parametrize("data", [alerts, tx])
def test_view(data):
    of, table = cm.detect_communities(bank_graph(data))
    bridges = set(cm.find_bridge_accounts(cm.to_undirected(bank_graph(data)), of).account)
    for r in table.itertuples():
        view = community_view(data, accounts, of, r.community, bridges)
        ids = {n["id"] for n in view["nodes"]}
        assert set(r.members) <= ids and all(e["a"] in ids and e["b"] in ids for e in view["edges"])
        assert view["center"] in r.members and view["groups"][0] == r.community
        json.dumps(view)
    chain = [{"sender_account": a, "receiver_account": b} for a, b in ("AB", "BC", "CA", "XC")]
    assert money_steps(chain) == {"A": 0, "B": 1, "C": 2, "X": 1}
