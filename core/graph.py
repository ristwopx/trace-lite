"""Готовит данные для графа. Рисует их ui/graph_component/index.html.

Колонка (col) = шаг движения денег слева направо.
"""
import networkx as nx
from .config import MID
from .explain import money, plural
from .rules import follows, index

LIMIT = 10      # счетов в колонке в режиме «Главные связи»


def make_nodes(cols, accounts):
    info = accounts.set_index("account")
    return [{"id": a, "col": c, "score": int(info.risk_score[a]), "reasons": info.reasons[a]} for a, c in cols.items()]


def scheme_view(scheme, accounts):
    """Одна схема: каждый перевод отдельной стрелкой, по порядку времени."""
    rows = [r for r in scheme["rows"] if r["sender_account"] != r["receiver_account"]]
    many_days = rows[0]["timestamp"].date() != rows[-1]["timestamp"].date()
    cols, received, edges = {}, {}, []
    for r in rows:
        a, b = r["sender_account"], r["receiver_account"]
        cols.setdefault(a, 0)
        cols.setdefault(b, cols[a] + 1)
        share = f"{r['amount'] / received[a]:.0%} от полученного" if received.get(a) else ""
        received[b] = received.get(b, 0) + r["amount"]
        edges.append({"a": a, "b": b, "amount": float(r["amount"]), "score": int(r["risk_score"]), "ids": r["transaction_id"],
                      "amountText": money(r["amount"]), "sub": f"{r['timestamp']:{'%d.%m %H:%M' if many_days else '%H:%M'}}",
                      "share": share, "why": r["reasons"]})
    return {"layout": "ring" if scheme["kind"] == "LOOP" else "flow", "play": True,
            "nodes": make_nodes(cols, accounts), "edges": edges, "more": []}


def account_view(tx, accounts, center, hops=1, show="main"):
    """Счёт в центре: слева откуда пришли деньги, справа куда ушли.

    На втором шаге учитывается время: справа только переводы после получения денег
    от центра, слева только поступления до перевода в центр.
    """
    tx = tx[tx.sender_account != tx.receiver_account]
    risk = dict(zip(accounts.account, accounts.risk_score))
    g = nx.MultiDiGraph()
    g.add_node(center)
    for r in tx.to_dict("records"):
        g.add_edge(r["sender_account"], r["receiver_account"], **r)
    links, cols, more = {}, {center: 0}, []

    def link(a, b, ok=lambda t: True):
        items = [d for d in g.get_edge_data(a, b, default={}).values() if ok(d["timestamp"])]
        return {"a": a, "b": b, "items": items, "sum": sum(d["amount"] for d in items),
                "score": max((d["risk_score"] for d in items), default=0)} if items else None

    def place(found, col):
        """found: счёт -> его связи. Оставляет самые важные счета, остальные считает."""
        rank = lambda a: (-max(l["score"] for l in found[a]), -risk[a], -sum(l["sum"] for l in found[a]), a)
        keep = sorted(found, key=rank)
        if show == "risk":
            keep = [a for a in keep if risk[a] >= MID or max(l["score"] for l in found[a]) >= MID]
        elif show == "main":
            keep = keep[:LIMIT]
        if len(found) > len(keep):
            more.append({"col": col, "text": "и ещё " + plural(len(found) - len(keep), "счёт", "счёта", "счетов")})
        if abs(col) == 2:       # ближе к своему соседу, чтобы стрелки меньше пересекались
            order = list(cols)
            near = lambda a: min(order.index(l["a"] if l["b"] == a else l["b"]) for l in found[a])
            keep.sort(key=near)
        for a in keep:
            cols[a] = col
            links.update({(l["a"], l["b"]): l for l in found[a]})

    left, right = {}, {}
    for a in set(g.predecessors(center)) | set(g.successors(center)):
        both = [l for l in (link(a, center), link(center, a)) if l]
        came = sum(l["sum"] if l["b"] == center else -l["sum"] for l in both)
        (left if came > 0 else right)[a] = both
    place(left, -1)
    place(right, 1)

    if hops == 2:
        near = [a for a, c in cols.items() if c]
        for col in (-2, 2):
            found = {}
            for a in near:
                if col > 0 and (center, a) in links:
                    start = min(d["timestamp"] for d in links[center, a]["items"])
                    pairs = [(b, link(a, b, lambda t: t > start)) for b in g.successors(a)]
                elif col < 0 and (a, center) in links:
                    end = max(d["timestamp"] for d in links[a, center]["items"])
                    pairs = [(b, link(b, a, lambda t: t < end)) for b in g.predecessors(a)]
                else:
                    continue
                for b, l in pairs:
                    if l and b in cols:
                        if b != center:
                            links.setdefault((l["a"], l["b"]), l)
                    elif l:
                        found.setdefault(b, []).append(l)
            place(found, col)

    edges = []
    for l in links.values():
        items = sorted(l["items"], key=lambda d: d["timestamp"])
        days = sorted({f"{d['timestamp']:%d.%m}" for d in items})
        n = plural(len(items), "перевод", "перевода", "переводов")
        edges.append({"a": l["a"], "b": l["b"], "amount": float(l["sum"]), "score": int(l["score"]),
                      "ids": ", ".join(d["transaction_id"] for d in items[:4]) + (" …" if len(items) > 4 else ""),
                      "amountText": money(l["sum"]), "sub": days[0] if len(items) == 1 else n, "share": "",
                      "why": max(items, key=lambda d: d["risk_score"])["reasons"],
                      "quiet": center not in (l["a"], l["b"]) and l["score"] < MID})
    return {"layout": "flow", "play": False, "center": center, "nodes": make_nodes(cols, accounts),
            "edges": edges, "more": more}


def money_steps(rows):
    """Колонка каждого счёта: деньги идут слева направо. Перевод, который замкнул бы круг, порядок не меняет."""
    g = nx.DiGraph()
    for r in rows:
        a, b = r["sender_account"], r["receiver_account"]
        g.add_nodes_from([a, b])
        if not g.has_edge(a, b) and not nx.has_path(g, b, a):
            g.add_edge(a, b)
    cols = {}
    for a in nx.topological_sort(g):
        cols[a] = max((cols[p] + 1 for p in g.predecessors(a)), default=0)
    for a in g:      # начало пути ставим рядом с первым получателем, чтобы стрелки были короче
        if not g.in_degree(a) and g.out_degree(a):
            cols[a] = min(cols[b] for b in g.successors(a)) - 1
    return cols


def community_view(tx, accounts, account_to_community, community, bridges=(), outside=8, limit=40):
    """Сообщество и ближайшие счета соседних сообществ. group у счёта: номер сообщества, по нему выбирается цвет."""
    risk = dict(zip(accounts.account, accounts.risk_score))
    rows = [r for r in tx.sort_values(["timestamp", "transaction_id"]).to_dict("records") if r["sender_account"] != r["receiver_account"]
            and community in (account_to_community.get(r["sender_account"]), account_to_community.get(r["receiver_account"]))]
    weight = {}
    for r in rows:
        for a in (r["sender_account"], r["receiver_account"]):
            weight[a] = weight.get(a, 0) + r["amount"]
    rank = lambda a: (-risk[a], -weight[a], a)
    members = sorted((a for a in weight if account_to_community.get(a) == community), key=rank)
    others = sorted((a for a in weight if account_to_community.get(a) != community), key=lambda a: (a not in bridges, *rank(a)))
    shown = set(members[:limit]) | set(others[:outside])
    rows = [r for r in rows if r["sender_account"] in shown and r["receiver_account"] in shown]
    cols = money_steps(rows)
    order = {}
    for c in sorted(set(cols.values())):      # рядом с теми, от кого пришли деньги
        came = lambda a: [order[r["sender_account"]] for r in rows if r["receiver_account"] == a and r["sender_account"] in order]
        column = sorted((a for a in cols if cols[a] == c), key=lambda a: (sum(came(a)) / len(came(a)) if came(a) else 0.5, *rank(a)))
        order.update({a: i / max(1, len(column) - 1) for i, a in enumerate(column)})
    pairs = {}
    for r in rows:
        pairs.setdefault((r["sender_account"], r["receiver_account"]), []).append(r)
    edges = []
    for (a, b), items in pairs.items():
        score = max(r["risk_score"] for r in items)
        edges.append({"a": a, "b": b, "amount": float(sum(r["amount"] for r in items)), "score": int(score),
                      "ids": ", ".join(r["transaction_id"] for r in items[:4]) + (" …" if len(items) > 4 else ""),
                      "amountText": money(sum(r["amount"] for r in items)),
                      "sub": f"{items[0]['timestamp']:%d.%m}" if len(items) == 1 else plural(len(items), "перевод", "перевода", "переводов"),
                      "share": "", "why": max(items, key=lambda r: r["risk_score"])["reasons"], "quiet": score < MID or len(pairs) > 13})
    nodes = make_nodes(dict(sorted(cols.items(), key=lambda x: (x[1], order[x[0]]))), accounts)
    for n in nodes:
        n.update(group=int(account_to_community[n["id"]]), tag="мост" if n["id"] in bridges else "")
    hidden = len(weight) - len(cols)
    last = max(cols.values(), default=0)
    more = [{"col": last, "text": "и ещё " + plural(hidden, "счёт", "счёта", "счетов")}] if hidden else []
    center = next((a for a in members if a in cols), "")
    return {"layout": "flow", "play": False, "center": center, "nodes": nodes, "edges": edges, "more": more,
            "groups": sorted({n["group"] for n in nodes}, key=lambda g: (g != community, g))}


def bank_graph(tx):
    g = nx.MultiDiGraph()
    for r in tx.to_dict("records"):
        g.add_edge(r["sender_account"], r["receiver_account"], **{k: r[k] for k in ("transaction_id", "timestamp", "amount", "risk_score")})
    return g


def add_wallets(view, g, scheme_ids=None, hops=2, min_confidence=50, limit=6):
    """Добавляет к готовому виду слой кошельков. g: граф из crypto_module.merge_into_graph.

    В схеме берём связи только по её операциям и готовые метки. В режиме счёта при одном шаге
    показываем кошельки самого счёта, при двух ещё кошельки соседей и вторую сторону крипто-переводов.
    """
    shown = {n["id"] for n in view["nodes"]}
    links = [(a, w, d) for a, w, d in g.edges(data=True) if d["kind"] == "link" and a in shown and d["link_confidence"] >= min_confidence
             and (scheme_ids is None or not d["bank_ids"] or scheme_ids & set(d["bank_ids"])) and (hops == 2 or a == view["center"])]
    links.sort(key=lambda x: (x[0] != view["center"], -x[2]["link_confidence"], x[0], x[1]))
    wallets = list(dict.fromkeys(w for _, w, _ in links))[:limit]
    flows = {}
    for a, b, d in g.edges(data=True):
        if d["kind"] == "crypto":
            flows.setdefault((a, b), []).append(d)
    worth = lambda items: sum(d["value_kzt"] for d in items if d["value_kzt"] == d["value_kzt"])      # без NaN
    if hops == 2:
        near = sorted(((worth(d), w) for (a, b), d in flows.items() for w in (a, b) if (a in wallets) != (b in wallets) and w not in wallets),
                      key=lambda x: (-x[0], x[1]))
        wallets += list(dict.fromkeys(w for _, w in near))[:max(0, limit - len(wallets))]
    view["wallets"] = [{"id": w, "label": g.nodes[w]["label"]} for w in wallets]
    view["links"] = [{"a": a, "b": w, "text": ("метка " if d["link_kind"] == "метка из файла" else "гипотеза ") + str(d["link_confidence"]),
                      "sure": d["link_kind"] == "метка из файла", "why": d["explanation"], "ids": list(d["bank_ids"])}
                     for a, w, d in links if w in wallets]
    view["crypto"] = []
    for (a, b), items in flows.items():
        if a in wallets and b in wallets:
            total = worth(items)
            view["crypto"].append({"a": a, "b": b, "amount": total, "amountText": money(total) if total else f"{items[0]['amount']:g} {items[0]['asset']}",
                                   "sub": f"{items[0]['timestamp']:%d.%m %H:%M}" if len(items) == 1 else plural(len(items), "перевод", "перевода", "переводов"),
                                   "ids": ", ".join(d["crypto_id"] for d in items[:4])})
    return view


def account_role(scheme, account):
    sends = any(r["sender_account"] == account for r in scheme["rows"])
    gets = any(r["receiver_account"] == account for r in scheme["rows"])
    if scheme["kind"] == "LOOP":
        return "участник кольца"
    return "промежуточный счёт" if sends and gets else "отправитель" if sends else "получатель"


def summarize_account(tx, account, schemes, top=5):
    """Место счёта в графе: соседи на 1-2 шага, транзитные переводы и схемы, в которых он участвует."""
    g = nx.Graph()
    g.add_nodes_from([account])
    g.add_edges_from(zip(tx.sender_account, tx.receiver_account))
    near = nx.single_source_shortest_path_length(g, account, cutoff=2)
    others = tx[tx.sender_account != tx.receiver_account]

    def partners(mine, other):
        part = others[others[mine] == account].groupby(other).amount.agg(["count", "sum"]).reset_index()
        part = part.sort_values(["sum", other], ascending=[False, True]).head(top)
        return [{"account": r[0], "transfers": int(r[1]), "sum": int(r[2])} for r in part.itertuples(index=False)]

    rows = others[(others.sender_account == account) | (others.receiver_account == account)]
    rows = rows.sort_values(["timestamp", "transaction_id"]).to_dict("records")
    out, inc = index(rows)
    transit = [{"received_id": e["transaction_id"], "sent_id": f["transaction_id"],
                "share_percent": round(100 * f["amount"] / e["amount"], 1),
                "minutes": int((f["timestamp"] - e["timestamp"]).total_seconds() // 60)}
               for e in inc[account] for f in follows(e, out)]
    found = []
    for s in schemes:
        if account in s["accounts"]:
            items = s["rows"]
            path = [items[0]["sender_account"]] + [r["receiver_account"] for r in items] if s["kind"] in ("CHAIN", "LOOP") else []
            found.append({"title": s["title"], "role": account_role(s, account), "accounts_total": len(s["accounts"]), "path": path,
                          "started": f"{items[0]['timestamp']:%Y-%m-%d %H:%M}", "largest_amount": int(max(r["amount"] for r in items)),
                          "transaction_ids": [r["transaction_id"] for r in items]})
    return {"neighbours_1_step": sum(d == 1 for d in near.values()), "neighbours_2_steps": sum(d == 2 for d in near.values()),
            "top_senders": partners("receiver_account", "sender_account"),
            "top_receivers": partners("sender_account", "receiver_account"), "transit": transit, "schemes": found}
