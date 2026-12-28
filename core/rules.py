"""Каждое попадание: (transaction_id, правило, баллы, причина, счета с ролью)."""
from collections import defaultdict
from datetime import timedelta as T
from statistics import median
from .config import *
from .explain import money, plural, times

ZERO = T(0)

def index(rows):
    out, inc = defaultdict(list), defaultdict(list)
    for r in rows:
        out[r["sender_account"]].append(r)
        inc[r["receiver_account"]].append(r)
    return out, inc

def follows(e, out, gap=T(minutes=CHAIN_GAP_MIN)):
    return [f for f in out.get(e["receiver_account"], [])
            if ZERO < f["timestamp"] - e["timestamp"] <= gap and f["amount"] >= BIG
            and e["amount"] >= BIG and MIN_RATIO <= f["amount"] / e["amount"] <= 1]

def ends(r):
    return [r["sender_account"], r["receiver_account"]]

def window(items, start, minutes):
    return [x for x in items if ZERO <= x["timestamp"] - start["timestamp"] <= T(minutes=minutes)]

def transit(e, f):
    """Доля пересланных денег и минуты между получением e и отправкой f."""
    return f"{f['amount'] / e['amount']:.1%}", int((f["timestamp"] - e["timestamp"]).total_seconds() // 60)

def chain(rows, out, inc):
    for e in rows:
        for f in follows(e, out):
            why = "Транзит: {} суммы переслано за {} мин".format(*transit(e, f))
            for r in (e, f):
                yield r, "CHAIN", 75, why, ends(r)

def loop(rows, out, inc):
    def walk(path):
        last = path[-1]
        for f in out.get(last["receiver_account"], []):
            if not (ZERO < f["timestamp"] - last["timestamp"] and f["timestamp"] - path[0]["timestamp"] <= T(hours=72)
                    and f["amount"] >= BIG and MIN_RATIO <= f["amount"] / last["amount"] <= 1):
                continue
            if f["receiver_account"] == path[0]["sender_account"] and len(path) >= 2:
                yield path + [f]
            elif len(path) < 3 and f["receiver_account"] not in [x["sender_account"] for x in path]:
                yield from walk(path + [f])
    for e in rows:
        if e["amount"] >= BIG:
            for p in walk([e]):
                for r in p:
                    yield r, "LOOP", 80, f"Кольцо: деньги вернулись на {p[0]['sender_account']} за {len(p)} перевода", ends(r)

def split(rows, out, inc):
    for e in rows:
        src = e["sender_account"]
        targets = defaultdict(list)
        for x in window(out[src], e, 60):
            for y in follows(x, out):
                targets[y["receiver_account"]].append((x, y))
        for dst, pairs in targets.items():
            mids = {x["receiver_account"] for x, _ in pairs}
            if len(mids) < 3:
                continue
            why = f"Сумма расщеплена на {plural(len(mids), 'счёт', 'счёта', 'счетов')} и снова собрана на {dst}"
            for pair in pairs:
                for r in pair:
                    yield r, "SPLIT", 80, why, ends(r)
            total = sum({x["transaction_id"]: x["amount"] for x, _ in pairs}.values())
            for s in inc.get(src, []):
                if ZERO < e["timestamp"] - s["timestamp"] <= T(hours=1) and total >= 0.8 * s["amount"]:
                    yield s, "SPLIT", 80, why, [src]

def struct(rows, out, inc):
    for limit in THRESHOLDS:
        near = lambda x: 0.9 * limit <= x["amount"] < limit
        for e in filter(near, rows):
            w = [x for x in window(out[e["sender_account"]], e, 1440)
                 if near(x) and x["receiver_account"] == e["receiver_account"]]
            if len(w) >= 3:
                why = f"Дробление: {plural(len(w), 'перевод', 'перевода', 'переводов')} чуть ниже {money(limit)} за сутки"
                for r in w:
                    yield r, "STRUCT", 75, why, ends(r)

def fanin_drain(rows, out, inc):
    for o in rows:
        acc = o["sender_account"]
        w = [x for x in inc.get(acc, []) if ZERO < o["timestamp"] - x["timestamp"] <= T(hours=48)]
        n = len({x["sender_account"] for x in w})
        if n >= 5 and o["amount"] >= 0.7 * sum(x["amount"] for x in w):
            why = f"Сбор от {plural(n, 'отправителя', 'отправителей', 'отправителей')} и вывод одним переводом"
            for x in w:
                yield x, "FANIN_DRAIN", 70, why, [acc]
            yield o, "FANIN_DRAIN", 70, why, ends(o)

def series(rows, out, inc):
    for e in rows:
        w = window(out[e["sender_account"]], e, 60)
        if len(w) >= 5:
            why = f"Серия: {plural(len(w), 'перевод', 'перевода', 'переводов')} за час"
            for r in w:
                night = r["timestamp"].hour < 6
                pts = 35 + 15 * (r["amount"] >= (NIGHT_MIN if night else BIG)) + 25 * night
                yield r, "SERIES", pts, why + (" ночью" if night else ""), [r["sender_account"]]

def single(rows, out, inc):
    amounts = sorted(r["amount"] for r in rows)
    p98 = amounts[int(0.98 * (len(amounts) - 1))]
    for a, items in out.items():
        prev = card = None
        for r in items:
            top = len(rows) >= 100 and r["amount"] >= max(p98, BIG)      # 2% самых крупных в файле
            if top or r["amount"] >= NOTABLE:
                others = [x["amount"] for x in items if x is not r]      # сама операция не должна завышать «обычную» сумму
                jump = r["amount"] / median(others) if others else 1
                if top or jump >= JUMP_MID:
                    yield (r, "OUTLIER", 70 if top and jump >= JUMP else 40, ("Очень крупная сумма" if top else "Крупная сумма")
                           + (f": {times(jump)} выше обычной для счёта" if jump >= 2 else ""), [a])
            if r["sender_account_age_days"] <= 30 and r["amount"] >= 100_000:
                yield r, "NEW_ACC", 20, f"Новый счёт ({r['sender_account_age_days']} дн.), крупная сумма", [a]
            if (r["channel"] == "card" and card and card["city"] != r["city"]
                    and r["timestamp"] - card["timestamp"] <= T(hours=1)):
                gap = int((r["timestamp"] - card["timestamp"]).total_seconds() // 60)
                yield r, "CARD_TWO_CITIES", 75, f"Карта за {gap} мин использована в двух городах: {card['city']} → {r['city']}", [a]
            elif prev and prev["city"] != r["city"] and r["timestamp"] - prev["timestamp"] <= T(hours=1):
                yield r, "GEO_JUMP", 10, f"Смена города: {prev['city']} → {r['city']} за час", [a]
            prev = r
            card = r if r["channel"] == "card" else card

def payout(rows, out, inc):
    """Смягчение: похоже на массовые выплаты."""
    for e in rows:
        a = e["sender_account"]
        w = window(out[a], e, 90)
        if (len({x["receiver_account"] for x in w}) >= 10
                and all(x["sender_account_age_days"] >= 365 and x["timestamp"].weekday() < 5
                        and 9 <= x["timestamp"].hour < 18 for x in w)
                and not any(y["amount"] >= BIG and ZERO < e["timestamp"] - y["timestamp"] <= T(hours=24) for y in inc.get(a, []))
                and not any(follows(x, out, T(hours=24)) for x in w)):
            for r in w:
                yield r, "PAYOUT", -30, "Похоже на массовые выплаты (риск снижен)", [a]

RULES = [chain, loop, split, struct, fanin_drain, series, single, payout]
