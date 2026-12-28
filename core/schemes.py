"""Собирает подозрительные операции в готовые схемы: цепочка, кольцо, сбор и т.д."""
from collections import defaultdict
from datetime import timedelta
import networkx as nx
from .config import MID

# Порядок важен: операция попадает в первую подходящую схему.
KINDS = [("SPLIT", "Расщепление и сбор"), ("LOOP", "Кольцо"), ("CHAIN", "Цепочка посредников"),
         ("FANIN_DRAIN", "Сбор и вывод"), ("STRUCT", "Дробление суммы"), ("SERIES", "Серия переводов")]
ONE_SENDER = {"STRUCT", "SERIES"}      # эти схемы строятся вокруг одного отправителя
MAX_GAP = timedelta(hours=48)


def group(rows, kind):
    """Операции одной схемы имеют общий счёт и идут с разрывом не больше 48 часов."""
    g, by_account = nx.Graph(), defaultdict(list)
    for r in sorted(rows, key=lambda r: (r["timestamp"], r["transaction_id"])):
        g.add_node(r["transaction_id"])
        ends = [r["sender_account"]] if kind in ONE_SENDER else [r["sender_account"], r["receiver_account"]]
        for a in ends:
            if by_account[a] and r["timestamp"] - by_account[a][-1]["timestamp"] <= MAX_GAP:
                g.add_edge(by_account[a][-1]["transaction_id"], r["transaction_id"])
            by_account[a].append(r)
    return [[r for r in rows if r["transaction_id"] in ids] for ids in nx.connected_components(g)]


def find_schemes(tx):
    moved = tx.sender_account != tx.receiver_account      # перевод самому себе деньги никуда не двигает
    rows = tx[moved & (tx.risk_score >= MID)].sort_values(["timestamp", "transaction_id"]).to_dict("records")
    used, schemes = set(), []
    for kind, title in KINDS:
        part = [r for r in rows if kind in r["rules"].split(", ") and r["transaction_id"] not in used]
        used |= {r["transaction_id"] for r in part}
        for items in group(part, kind):
            if len(items) < 2:
                continue
            schemes.append({"id": f"{kind}-{items[0]['transaction_id']}", "kind": kind, "title": title, "rows": items,
                            "score": max(r["risk_score"] for r in items),
                            "accounts": {a for r in items for a in (r["sender_account"], r["receiver_account"])}})
    order = [k for k, _ in KINDS]
    order.insert(0, order.pop(order.index("CHAIN")))      # цепочки посредников показываем первыми
    return sorted(schemes, key=lambda s: (order.index(s["kind"]), -len(s["rows"]), s["rows"][0]["timestamp"]))
