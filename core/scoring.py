from collections import defaultdict
import pandas as pd
from .config import *
from .rules import RULES, index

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
            hits[tid][name] = max((pts, why), hits[tid].get(name, (pts, why)))
            for a in accounts:
                roles[a].add((tid, name))
    result = []
    for r in rows:
        h = dict(hits.get(r["transaction_id"], {}))
        if STRUCTURAL & set(h):
            h.pop("PAYOUT", None)
        score = max(0, min(100, sum(p for p, _ in h.values())))
        why = [w for _, w in sorted(h.values(), key=lambda v: -abs(v[0]))[:3]]
        result.append((r["transaction_id"], score, level(score), ", ".join(sorted(h)), "; ".join(why)))
    tx = pd.DataFrame(result, columns=["transaction_id", "risk_score", "risk_level", "rules", "reasons"])
    return df.merge(tx, on="transaction_id"), score_accounts(df, tx, roles)

def score_accounts(df, tx, roles):
    scores = dict(zip(tx.transaction_id, tx.risk_score))
    reasons = dict(zip(tx.transaction_id, tx.reasons))
    chain_ids = set(tx[tx.rules.str.contains("CHAIN")].transaction_id)
    links = df[df.transaction_id.isin(chain_ids)]
    sources = set(links.sender_account) - set(links.receiver_account)
    result = []
    for a in sorted(set(df.sender_account) | set(df.receiver_account)):
        hit = roles.get(a, set())
        best = max((t for t, _ in hit), key=lambda t: (scores[t], t), default=None)
        score, why = 0, ""
        if best:
            names = {n for _, n in hit}
            score = min(100, scores[best] + 5 * (len(names) - 1))
            why = reasons[best]
            if a in sources and not names & {"LOOP", "SPLIT", "STRUCT", "FANIN_DRAIN"}:
                score, why = min(score, 69), "Источник цепочки, возможно пострадавший; " + why
        result.append((a, score, level(score), why))
    return pd.DataFrame(result, columns=["account", "risk_score", "risk_level", "reasons"]).sort_values(
        ["risk_score", "account"], ascending=[False, True])
