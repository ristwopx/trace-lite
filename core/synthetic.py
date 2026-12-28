"""Выдуманный набор операций с разметкой для честной проверки правил.

Операции создаются заново, а не берутся из transactions.csv: иначе правила проверяли бы сами себя.
Среди схем есть и такие, которые правила пропускают (медленная цепочка, малые суммы, другой порог), а среди обычных
операций такие, на которых правила ошибаются (сбор на поездку, перевод родственнику). Пропорции выбрали мы сами,
поэтому результат показывает сильные и слабые места правил, а не точность на разметке жюри.
"""
from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from .io import COLUMNS

CITIES = ["Актобе", "Астана", "Алматы", "Караганда", "Атырау", "Шымкент", "Уральск"]
START = datetime(2027, 3, 1)


def make_labeled_dataset(seed: int = 1, ordinary: int = 850) -> pd.DataFrame:
    """Колонки transactions.csv плюс label (1: подозрительная) и scenario. Один seed всегда даёт один набор."""
    rng = np.random.default_rng(seed)
    people = [f"SYN{i:04}" for i in range(1, 161)]
    shops = [f"SYN{i:04}" for i in range(161, 173)]
    fresh = iter(f"SYN{i:04}" for i in range(201, 600))              # новые счета для схем
    home = {a: CITIES[rng.integers(len(CITIES))] for a in people}
    usual = {a: float(np.exp(rng.normal(9.3, 0.6))) for a in people}      # обычный перевод около 11 000 ₸
    age = {a: int(rng.integers(120, 2800)) for a in people + shops}
    rows: list[tuple] = []

    def pick(n: int = 1) -> list[str]:
        return [people[i] for i in rng.choice(len(people), n, replace=False)]

    def moment(first: int = 8, last: int = 22) -> datetime:
        return START + timedelta(days=int(rng.integers(0, 29)), hours=int(rng.integers(first, last)), minutes=int(rng.integers(60)), seconds=int(rng.integers(60)))

    def add(t: datetime, a: str, b: str, amount: float, label: int, scenario: str, channel: str = "mobile", city: str | None = None) -> None:
        if a not in age:
            age[a] = int(rng.integers(1, 30))
        days = age[a] + (t - START).days
        rows.append((t, a, b, int(max(500, round(amount, -1))), channel, city or home.get(a, CITIES[0]), days, label, scenario))

    # ---------- обычная жизнь ----------
    for _ in range(ordinary):
        a = pick()[0]
        shop = rng.random() < 0.45
        b = shops[rng.integers(len(shops))] if shop else next(p for p in pick(2) if p != a)
        channel = ["mobile", "card", "web", "atm"][rng.choice(4, p=[0.5, 0.27, 0.16, 0.07])]
        add(moment(7, 24), a, b, usual[a] * float(np.exp(rng.normal(0, 0.55))), 0, "обычная операция", channel)
    for _ in range(2):      # зарплата
        boss, t = pick()[0], moment(10, 11)
        while t.weekday() > 4:
            t += timedelta(days=1)
        age[boss] = 1500
        for b in pick(14):
            if b != boss:
                t += timedelta(minutes=float(rng.uniform(0.5, 4)))
                add(t, boss, b, float(rng.uniform(150_000, 400_000)), 0, "зарплата", "web")
    for _ in range(6):      # машина, техника, ремонт
        a = pick()[0]
        add(moment(), a, shops[rng.integers(len(shops))], usual[a] * float(rng.uniform(8, 45)), 0, "крупная покупка", str(rng.choice(["card", "web"])))
    for _ in range(2):      # подарок: всем поровну, деньги остаются
        host, *friends = pick(10)
        t = moment(10, 14)
        for b in friends:
            add(t + timedelta(minutes=float(rng.uniform(0, 400))), b, host, 5_000, 0, "сбор на подарок")
    host, *parents = pick(9)      # сбор на поездку: собрали и сразу оплатили
    t, total = moment(9, 11), 0
    for b in parents:
        total += (part := int(rng.integers(15, 30)) * 1_000)
        add(t + timedelta(minutes=float(rng.uniform(0, 500))), b, host, part, 0, "сбор на поездку")
    add(t + timedelta(minutes=float(rng.uniform(520, 700))), host, shops[0], total, 0, "сбор на поездку")
    for _ in range(2):      # получил и передал родственнику
        a, b, c = pick(3)
        t, amount = moment(), float(rng.uniform(60_000, 150_000))
        add(t, a, b, amount, 0, "перевод родственнику")
        add(t + timedelta(minutes=float(rng.uniform(10, 50))), b, c, amount * float(rng.uniform(0.91, 1)), 0, "перевод родственнику")
    for _ in range(3):      # поездка: карта в другом городе через несколько часов
        a = pick()[0]
        t = moment(7, 12)
        add(t, a, shops[1], usual[a], 0, "поездка", "card")
        add(t + timedelta(hours=float(rng.uniform(5, 9))), a, shops[2], usual[a], 0, "поездка", "card", CITIES[(CITIES.index(home[a]) + 1) % 7])

    # ---------- подозрительные схемы ----------
    def chain(name: str, low: float, high: float, gap: tuple[float, float]) -> None:
        a, t, amount = pick()[0], moment(9, 19), float(rng.uniform(low, high))
        for _ in range(int(rng.integers(3, 6))):
            b = next(fresh)
            add(t, a, b, amount, 1, name)
            a, t, amount = b, t + timedelta(minutes=float(rng.uniform(*gap))), amount * float(rng.uniform(0.93, 0.985))

    for _ in range(3):
        chain("цепочка посредников", 300_000, 800_000, (8, 50))
    chain("медленная цепочка", 200_000, 600_000, (75, 240))
    chain("цепочка с малыми суммами", 18_000, 45_000, (8, 50))
    ring, t, amount = pick(4), moment(9, 12), float(rng.uniform(120_000, 300_000))
    for a, b in zip(ring, ring[1:] + ring[:1]):
        add(t, a, b, amount, 1, "кольцо", "web")
        t, amount = t + timedelta(minutes=float(rng.uniform(40, 200))), amount * 0.99
    source, hub, end, t = pick()[0], next(fresh), next(fresh), moment(9, 18)
    total = float(rng.uniform(500_000, 900_000))
    add(t, source, hub, total, 1, "расщепление и сбор", "web")
    for share in rng.dirichlet([20, 20, 20]):
        middle, t1 = next(fresh), t + timedelta(minutes=float(rng.uniform(8, 25)))
        add(t1, hub, middle, total * 0.97 * share, 1, "расщепление и сбор")
        add(t1 + timedelta(minutes=float(rng.uniform(10, 45))), middle, end, total * 0.94 * share, 1, "расщепление и сбор")
    for limit in (50_000, 100_000, 200_000):      # порог 200 000 правилам неизвестен
        (a, b), t = pick(2), moment(10, 14)
        for _ in range(int(rng.integers(4, 7))):
            add(t, a, b, limit - int(rng.integers(1, 9)) * 100, 1, "дробление" if limit < 200_000 else "дробление под 200 000")
            t += timedelta(minutes=float(rng.uniform(15, 60)))
    for _ in range(2):
        hub, t, total = next(fresh), moment(9, 12), 0.0
        for b in pick(int(rng.integers(7, 12))):
            total += (part := float(rng.uniform(12_000, 45_000)))
            add(t + timedelta(minutes=float(rng.uniform(0, 900))), b, hub, part, 1, "сбор и вывод")
        add(t + timedelta(minutes=float(rng.uniform(930, 1200))), hub, next(fresh), total * 0.95, 1, "сбор и вывод")
    for _ in range(2):
        a, t = pick()[0], moment(1, 4)
        for b in pick(6):
            if b != a:
                add(t, a, b, float(rng.uniform(15_000, 120_000)), 1, "ночная серия")
                t += timedelta(minutes=float(rng.uniform(1, 6)))
    for _ in range(3):
        a, t = pick()[0], moment(9, 20)
        add(t, a, shops[3], usual[a], 0, "обычная операция", "card")
        add(t + timedelta(minutes=float(rng.uniform(10, 45))), a, shops[4], usual[a] * 1.5, 1, "карта в двух городах", "card", CITIES[(CITIES.index(home[a]) + 3) % 7])
    for _ in range(3):
        a = pick()[0]
        add(moment(), a, shops[rng.integers(len(shops))], usual[a] * float(rng.uniform(30, 150)), 1, "крупный вывод", "web")

    df = pd.DataFrame(rows, columns=[*COLUMNS[1:], "label", "scenario"]).sort_values(["timestamp", "sender_account"], kind="stable").reset_index(drop=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.floor("s")
    df.insert(0, "transaction_id", [f"S{i:06}" for i in range(1, len(df) + 1)])
    return df
