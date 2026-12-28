"""Поиск сообществ (бонус): группы счетов, которые чаще переводят деньги друг другу, и счета-мосты между ними.

Сообщество это группа по активности, а не вывод о том, что люди действуют вместе. Модуль только читает
готовые оценки: риск-скор и results.csv от алгоритма и его настроек не зависят.
"""
from __future__ import annotations

import math
from collections import Counter
from itertools import combinations
from typing import Any, Sequence

import networkx as nx
import pandas as pd

from .config import HIGH

NOTE = "Сообщество: группа по активности переводов, а не вывод о сговоре"
SEED = 42
METHODS = {"louvain": "Louvain", "components": "Связные островки", "greedy": "Greedy modularity"}
WEIGHTS = {"log_amount": "Сумма (сглаженная)", "count": "Число переводов"}
COLUMNS = ["community", "accounts", "members"]
SUMMARY = ["community", "accounts", "transactions", "volume", "outside_transactions", "high_risk", "high_risk_share", "mean_risk", "max_risk"]
BRIDGES = ["account", "community", "other_communities", "links_outside", "schemes"]


def resolve_method(method: str) -> tuple[str, str]:
    """Какой алгоритм сработает на самом деле и что сказать пользователю, если пришлось его заменить."""
    if method not in METHODS:
        raise ValueError(f"Неизвестный алгоритм: {method}")
    if method == "louvain" and not hasattr(nx.community, "louvain_communities"):
        return "greedy", "Louvain недоступен в этой версии NetworkX, использован Greedy modularity."
    return method, ""


def to_undirected(G_multi: nx.Graph, weight_mode: str = "log_amount") -> nx.Graph:
    """Одно ребро на пару счетов. Вес: log(1 + сумма) или число переводов. Порядок узлов всегда одинаков."""
    if weight_mode not in WEIGHTS:
        raise ValueError(f"Неизвестный вес рёбер: {weight_mode}")
    total: Counter[tuple[str, str]] = Counter()
    count: Counter[tuple[str, str]] = Counter()
    for a, b, d in G_multi.edges(data=True):
        if a != b:
            pair = (a, b) if a < b else (b, a)
            total[pair] += d.get("amount", 0)
            count[pair] += 1
    g = nx.Graph()
    g.add_nodes_from(sorted(G_multi))
    for pair in sorted(count):
        weight = math.log1p(total[pair]) if weight_mode == "log_amount" else count[pair]
        g.add_edge(*pair, weight=weight or 1e-9, transfers=count[pair], amount=total[pair])
    return g


def _partition(g: nx.Graph, method: str, resolution: float, seed: int) -> list[set[str]]:
    if not g.number_of_edges():
        return [{a} for a in g]
    if method == "components":
        return [set(c) for c in nx.connected_components(g)]
    names = list(g)
    numbered = nx.convert_node_labels_to_integers(g)      # с числами результат не зависит от случайного порядка строк в Python
    if method == "louvain":
        found = nx.community.louvain_communities(numbered, weight="weight", resolution=resolution, seed=seed)
    else:
        found = nx.community.greedy_modularity_communities(numbered, weight="weight", resolution=resolution)
    return [{names[i] for i in c} for c in found]


def detect_communities(G_multi: nx.Graph, method: str = "louvain", weight_mode: str = "log_amount",
                       resolution: float = 1.0) -> tuple[dict[str, int], pd.DataFrame]:
    """Возвращает (счёт -> номер сообщества, таблица community, accounts, members). Номер 1 у самого большого.

    components: слабо связные компоненты, то есть группы, между которыми нет ни одного перевода.
    louvain, greedy: плотные группы по весам. Если Louvain недоступен, работает greedy, см. resolve_method.
    """
    used, _ = resolve_method(method)
    groups = sorted(_partition(to_undirected(G_multi, weight_mode), used, resolution, SEED), key=lambda c: (-len(c), min(c)))
    table = pd.DataFrame([(i, len(c), sorted(c)) for i, c in enumerate(groups, 1)], columns=COLUMNS)
    return {a: i for i, c in enumerate(groups, 1) for a in sorted(c)}, table


def stability(G_multi: nx.Graph, weight_mode: str = "log_amount", resolution: float = 1.0, runs: int = 10) -> float:
    """Насколько похожи разбиения Louvain при разных начальных условиях: 1 одинаковы, около 0 совпадают случайно.

    Это скорректированный индекс Рэнда, средний по всем парам запусков.
    """
    g = to_undirected(G_multi, weight_mode)
    if not g.number_of_edges() or not hasattr(nx.community, "louvain_communities"):
        return 1.0
    results = [{a: i for i, c in enumerate(_partition(g, "louvain", resolution, seed)) for a in c} for seed in range(runs)]
    pairs = lambda values: sum(k * (k - 1) / 2 for k in values)
    everything = len(g) * (len(g) - 1) / 2

    def same(x: dict[str, int], y: dict[str, int]) -> float:
        both = pairs(Counter((x[a], y[a]) for a in g).values())
        px, py = pairs(Counter(x.values()).values()), pairs(Counter(y.values()).values())
        chance, best = px * py / everything, (px + py) / 2
        return 1.0 if best == chance else (both - chance) / (best - chance)
    scores = [same(x, y) for x, y in combinations(results, 2)]
    return max(0.0, sum(scores) / len(scores)) if scores else 1.0


def find_bridge_accounts(G_undirected: nx.Graph, account_to_community: dict[str, int],
                         schemes: Sequence[dict[str, Any]] = ()) -> pd.DataFrame:
    """Счета, у которых есть переводы со счетами из двух и более сообществ, а также счета из двух и более схем."""
    part_of = Counter(a for s in schemes for a in s["accounts"])
    rows = []
    for a, own in account_to_community.items():
        near = [b for b in G_undirected[a] if b != a and b in account_to_community] if a in G_undirected else []
        others = sorted({account_to_community[b] for b in near} - {own})
        if len({account_to_community[b] for b in near}) >= 2 or part_of[a] >= 2:
            rows.append((a, own, tuple(others), sum(account_to_community[b] != own for b in near), part_of[a]))
    rows.sort(key=lambda r: (-len(r[2]), -r[4], -r[3], r[0]))
    return pd.DataFrame(rows, columns=BRIDGES)


def summarize_communities(communities_df: pd.DataFrame, df_tx: pd.DataFrame, account_risk_df: pd.DataFrame) -> pd.DataFrame:
    """Риски и объёмы. Переводы и суммы считаются внутри сообщества, переводы наружу отдельно."""
    of = {a: r.community for r in communities_df.itertuples() for a in r.members}
    risk = dict(zip(account_risk_df.account, account_risk_df.risk_score))
    sender, receiver = df_tx.sender_account.map(of), df_tx.receiver_account.map(of)
    rows = []
    for r in communities_df.itertuples():
        inside = (sender == r.community) & (receiver == r.community)
        scores = [risk.get(a, 0) for a in r.members]
        high = sum(s >= HIGH for s in scores)
        rows.append((r.community, r.accounts, int(inside.sum()), float(df_tx.amount[inside].sum()),
                     int(((sender == r.community) ^ (receiver == r.community)).sum()), high, high / len(scores),
                     sum(scores) / len(scores), max(scores)))
    table = pd.DataFrame(rows, columns=SUMMARY)
    return table.sort_values(["high_risk", "volume", "community"], ascending=[False, False, True]).reset_index(drop=True)
