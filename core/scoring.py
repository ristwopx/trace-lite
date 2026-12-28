from collections import defaultdict
import pandas as pd
from .config import *
from .explain import calm_account, calm_transaction, money
from .rules import RULES, follows, index, transit

def level(score):
    return "высокий" if score >= HIGH else "средний" if score >= MID else "низкий"

def score_all(df):
    """Единственное место расчёта: им пользуются и UI, и экспорт."""
    rows = df.sort_values(["timestamp", "transaction_id"]).to_dict("records")
    out, inc = index(rows)
    hits, roles = defaultdict(dict), defaultdict(set)
    for rule in RULES:
        for r, name, pts, why, accounts in rule(rows, out, inc):
            tid = r["transaction_id"]
            if name not in hits[tid] or pts > hits[tid][name][0]:
                hits[tid][name] = (pts, why)
            for a in accounts:
                roles[a].add((tid, name))
    result = []
    for r in rows:
        h = dict(hits.get(r["transaction_id"], {}))
        if STRUCTURAL & set(h):
            h.pop("PAYOUT", None)
        score = max(0, min(100, sum(p for p, _ in h.values())))
        why = [w for _, w in sorted(h.values(), key=lambda v: -abs(v[0]))[:3]] or [calm_transaction(r, out)]
        result.append((r["transaction_id"], score, level(score), ", ".join(sorted(h)), "; ".join(why)))
    tx = pd.DataFrame(result, columns=["transaction_id", "risk_score", "risk_level", "rules", "reasons"])
    return df.merge(tx, on="transaction_id"), score_accounts(df, tx, roles, hits, out, inc)

def account_evidence(a, role, hits, kept, links):
    """Признаки самого счёта: правило, причина и операции. Чужие проценты и возраст сюда не попадают."""
    found = {}
    for tid, name in sorted(role):
        if name in kept[tid] and name != "CHAIN":
            pts, why = hits[tid][name]
            found.setdefault((name, why), [pts, []])[1].append(tid)
    evidence = [{"rule": n, "reason": why, "points": pts, "transaction_ids": ids} for (n, why), (pts, ids) in found.items()]

    def add(why, pairs):
        ids = sorted({r["transaction_id"] for pair in pairs for r in pair})
        evidence.append({"rule": "CHAIN", "reason": why, "points": 75, "transaction_ids": ids})

    middle, first, last = links["middle"][a], links["first"][a], links["last"][a]
    for e, f in middle:
        add("Транзит: {} суммы переслано за {} мин".format(*transit(e, f)), [(e, f)])
    if not middle and first:
        share, minutes = transit(*first[0])
        add(f"Отправил {money(first[0][0]['amount'])}, получатель переслал дальше {share} за {minutes} мин" if len(first) == 1
            else f"Отправил переводы ({len(first)}), получатели переслали их дальше в течение часа", first)
    if not middle and last:
        add(f"Получил {money(last[0][1]['amount'])} от счёта, к которому деньги пришли на {transit(*last[0])[1]} мин раньше" if len(last) == 1
            else f"Получил переводы ({len(last)}) от счетов, к которым деньги пришли менее чем за час до этого", last)
    return sorted(evidence, key=lambda x: (-abs(x["points"]), x["transaction_ids"]))

def score_accounts(df, tx, roles, hits, out, inc):
    scores = dict(zip(tx.transaction_id, tx.risk_score))
    kept = {t: set(r.split(", ")) for t, r in zip(tx.transaction_id, tx.rules)}
    links = {"first": defaultdict(list), "middle": defaultdict(list), "last": defaultdict(list)}
    for items in out.values():
        for e in items:
            for f in follows(e, out):
                for place, a in (("first", e["sender_account"]), ("middle", e["receiver_account"]), ("last", f["receiver_account"])):
                    links[place][a].append((e, f))
    sources = set(links["first"]) - set(links["middle"]) - set(links["last"])
    result = []
    for a in sorted(set(df.sender_account) | set(df.receiver_account)):
        role = roles.get(a, set())
        hit = {(t, n) for t, n in role if n != "PAYOUT"}
        best = max((t for t, _ in hit), key=lambda t: (scores[t], t), default="")
        evidence = account_evidence(a, role, hits, kept, links)
        for name in sorted((kept.get(best, set()) & STRUCTURAL) - {n for _, n in role}):      # начал схему, но сам её не ведёт
            pts, why = hits[best][name]
            evidence.insert(0, {"rule": name, "reason": f"Перевод {best} входит в схему: {why[0].lower() + why[1:]}",
                                "points": pts, "transaction_ids": [best]})
        if not best:
            score, why = 0, calm_account(a, out, inc, scores)
        else:
            names = {n for _, n in hit}
            score = min(100, scores[best] + 5 * (len(names) - 1))
            texts = list({x["rule"]: x["reason"] for x in reversed(evidence)}.values())[::-1]      # по одной причине на правило
            if a in sources and not names & {"LOOP", "SPLIT", "STRUCT", "FANIN_DRAIN"}:
                score, texts = min(score, 69), ["Источник цепочки, возможно пострадавший"] + texts
            why = "; ".join(texts[:3])
        result.append((a, score, level(score), why, evidence, best))
    return pd.DataFrame(result, columns=["account", "risk_score", "risk_level", "reasons", "evidence", "top_transaction"]
                        ).sort_values(["risk_score", "account"], ascending=[False, True])
