"""Блокчейн-модуль (бонус): ищет возможные связи банковских счетов с крипто-кошельками.

Только учебные данные. Найденная связь это гипотеза по совпадению сумм и времени, а не доказательство
владения. Модуль лишь читает готовые оценки: риск-скор и results.csv от него не зависят.

Логика обмена «с рук на руки»: один человек переводит тенге, другой отдаёт ему криптовалюту. Поэтому
  отправитель тенге  <-> кошелёк, который получил крипту;
  получатель тенге   <-> кошелёк, который её отдал.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd

from .config import HIGH, MID, MIN_RATIO
from .explain import money, plural
from .io import read_table

NOTE = "Гипотеза: косвенное совпадение, а не доказательство владения кошельком"
MAX_ROWS = 50_000
FAN_MIN, FAN_HOURS, FAN_SUM = 3, 24, 100_000      # веер: от 3 переводов за сутки, вместе от 100 000 ₸
MAX_HEURISTIC = 90                                # совпадение никогда не даёт полной уверенности
MIN_CONFIDENCE = 50                               # слабее этого не показываем на графе и не передаём ассистенту
MAX_BOOST = 15

COLUMNS = {      # поле -> допустимые названия колонки, первое найденное побеждает
    "tx_id": ["tx_hash", "tx_id", "txid", "hash", "transaction_hash", "transaction_id"],
    "timestamp": ["timestamp", "time", "datetime", "date", "block_time", "block_timestamp"],
    "from_wallet": ["from_wallet", "sender_wallet", "wallet_from", "from_address", "from", "sender"],
    "to_wallet": ["to_wallet", "receiver_wallet", "wallet_to", "to_address", "to", "receiver", "recipient"],
    "amount": ["amount", "quantity", "qty", "amount_crypto", "value"],
    "asset": ["asset", "currency", "token", "symbol", "coin"],
    "value_kzt": ["value_kzt", "kzt_value", "amount_kzt"],
    "value_usd": ["value_usd", "usd_value", "amount_usd"],
    "value_any": ["usd_or_kzt_value", "fiat_value"],
}
REQUIRED = {"timestamp": "timestamp", "from_wallet": "from_wallet (или sender_wallet)",
            "to_wallet": "to_wallet (или receiver_wallet)", "amount": "amount"}
USD_ASSETS = {"USDT", "USDC", "USD", "USD_TEST", "USDT_TEST"}
KZT_ASSETS = {"KZT", "KZT_TEST"}
REAL_ADDRESS = re.compile(r"0x[0-9a-fA-F]{40}|T[1-9A-HJ-NP-Za-km-z]{33}|bc1[02-9ac-hj-np-z]{25,60}|[13][1-9A-HJ-NP-Za-km-z]{25,34}")
LINK_COLUMNS = ["account", "wallet", "role", "kind", "link_confidence", "explanation", "bank_ids", "crypto_ids",
                "minutes", "bank_amount", "crypto_value"]


# ---------- загрузка ----------

@dataclass(frozen=True)
class CryptoData:
    df: pd.DataFrame                       # crypto_id, timestamp, from_wallet, to_wallet, amount, asset, value_kzt
    metrics: dict[str, Any]
    warnings: list[str] = field(default_factory=list)


def _rename(raw: pd.DataFrame, names: dict[str, list[str]]) -> pd.DataFrame:
    clean = {re.sub(r"[\s-]+", "_", str(c).strip().lower()): c for c in raw.columns}
    found = {f: next((clean[n] for n in options if n in clean), None) for f, options in names.items()}
    return pd.DataFrame({f: raw[c] for f, c in found.items() if c is not None})


def _number(s: pd.Series) -> pd.Series:
    """Числа с пробелами и запятой тоже читаем; всё непонятное и бесконечное становится NaN."""
    text = s.astype(str).str.replace(r"\s", "", regex=True)
    text = text.where(~text.str.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?"), text.str.replace(",", ""))
    return pd.to_numeric(text.str.replace(",", "."), errors="coerce").replace([np.inf, -np.inf], np.nan)


def _time(value: Any) -> pd.Timestamp:
    """ISO или YYYY-MM-DD HH:MM:SS. Время с часовым поясом переводим в UTC+5, как в Казахстане."""
    if not re.match(r"\s*\d{4}-\d{2}-\d{2}", str(value)):
        return pd.NaT
    t = pd.to_datetime(str(value).strip(), errors="coerce")
    return t if t is pd.NaT or t.tzinfo is None else t.tz_convert("Etc/GMT-5").tz_localize(None)


def _wallet(s: pd.Series) -> pd.Series:
    """Адреса 0x… не зависят от регистра, у остальных регистр важен."""
    s = s.where(s.notna(), "").astype(str).str.strip()
    return s.where(~s.str.startswith(("0x", "0X")), s.str.lower())


def load_and_validate_crypto_csv(uploaded_file: Any, value_currency: str = "KZT", usd_rate: float | None = None) -> CryptoData:
    """Читает второй CSV. Без нужных колонок бросает ValueError, плохие строки пропускает и считает.

    value_currency: в чём указана колонка usd_or_kzt_value ("KZT" или "USD").
    usd_rate: сколько тенге в долларе. Без него суммы в USD не пересчитываются: курс мы не угадываем.
    """
    raw = read_table(uploaded_file)
    df = _rename(raw, COLUMNS)
    missing = [title for f, title in REQUIRED.items() if f not in df]
    if missing:
        hint = " Похоже, это файл банковских операций: загрузите его в первое поле." if "sender_account" in raw.columns else ""
        raise ValueError("В файле с крипто-переводами нет колонок: " + ", ".join(missing) + "." + hint)
    if df.empty:
        raise ValueError("В файле с крипто-переводами нет строк.")
    if len(df) > MAX_ROWS:
        raise ValueError(f"Слишком большой файл: {len(df)} строк, можно до {MAX_ROWS}.")
    warnings, total = [], len(df)
    df = df.drop_duplicates().copy()
    if len(df) < total:
        warnings.append(f"Убраны полные повторы строк: {total - len(df)}.")
    df["timestamp"] = pd.to_datetime(df["timestamp"].map(_time))
    df["amount"] = _number(df["amount"])
    df["from_wallet"], df["to_wallet"] = _wallet(df["from_wallet"]), _wallet(df["to_wallet"])
    df["asset"] = df["asset"].where(df["asset"].notna(), "").astype(str).str.strip().str.upper() if "asset" in df else ""
    good = (df.timestamp.notna() & (df.amount > 0) & (df.from_wallet != "") & (df.to_wallet != "") & (df.from_wallet != df.to_wallet))
    if not good.any():
        raise ValueError("Нет ни одной пригодной строки: проверьте даты (YYYY-MM-DD HH:MM:SS), суммы и кошельки.")
    if (~good).any():
        warnings.append(f"Пропущены строки с неверной датой, суммой или кошельком: {int((~good).sum())}.")
    df = df[good].copy()

    # Сумма в тенге: из своей колонки, из общей, из USD по заданному курсу или прямо из amount.
    value = pd.Series(np.nan, index=df.index)
    columns = [("value_kzt", 1.0), ("value_any", 1.0 if value_currency == "KZT" else usd_rate), ("value_usd", usd_rate)]
    for name, rate in columns:
        if name in df and rate:
            value = value.fillna(_number(df[name]) * rate)
    value = value.fillna(df.amount.where(df.asset.isin(KZT_ASSETS)))
    if usd_rate:
        value = value.fillna((df.amount * usd_rate).where(df.asset.isin(USD_ASSETS)))
    df["value_kzt"] = value.where(value > 0)
    if "value_any" in df:
        warnings.append(f"Колонка с приведённой суммой прочитана как {'тенге' if value_currency == 'KZT' else 'USD'}.")
    empty = int(df.value_kzt.isna().sum())
    if empty:
        warnings.append(f"Переводов без суммы в тенге: {empty}. Их не с чем сравнить, в поиске связей по сумме они не участвуют.")

    # ID: из файла или детерминированный по содержимому строки. Повторный ID получает номер.
    content = df[["timestamp", "from_wallet", "to_wallet", "amount", "asset"]].astype(str).agg("|".join, axis=1)
    made = content.map(lambda s: "CX" + hashlib.sha256(s.encode()).hexdigest()[:10])
    given = df["tx_id"].where(df["tx_id"].notna(), "").astype(str).str.strip() if "tx_id" in df else pd.Series("", index=df.index)
    ids = given.where(given != "", made)
    n = ids.groupby(ids).cumcount()
    df["crypto_id"] = ids.where(n == 0, ids + "#" + (n + 1).astype(str))
    if pd.concat([df.from_wallet, df.to_wallet]).map(lambda w: bool(REAL_ADDRESS.fullmatch(w))).any():
        warnings.append("Некоторые адреса похожи на настоящие. По правилам кейса нужны только учебные данные.")
    df = df[["crypto_id", "timestamp", "from_wallet", "to_wallet", "amount", "asset", "value_kzt"]]
    df = df.sort_values(["timestamp", "crypto_id"]).reset_index(drop=True)
    metrics = {"transfers": len(df), "wallets": len(set(df.from_wallet) | set(df.to_wallet)), "volume_kzt": float(df.value_kzt.sum()),
               "without_value": empty, "start": df.timestamp.min(), "end": df.timestamp.max()}
    return CryptoData(df, metrics, warnings)


def load_bridge_csv(uploaded_file: Any) -> pd.DataFrame:
    """Файл готовых меток: account_id, wallet_address, relation_type, confidence (0-1 или 0-100)."""
    df = _rename(read_table(uploaded_file), {"account": ["account_id", "account"], "wallet": ["wallet_address", "wallet"],
                                             "relation": ["relation_type", "relation"], "confidence": ["confidence"]})
    if not {"account", "wallet"} <= set(df):
        raise ValueError("В файле меток нужны колонки account_id и wallet_address.")
    df["account"], df["wallet"] = df.account.where(df.account.notna(), "").astype(str).str.strip(), _wallet(df.wallet)
    df["relation"] = df["relation"].where(df["relation"].notna(), "").astype(str).str.strip().str[:80] if "relation" in df else ""
    score = _number(df["confidence"]) if "confidence" in df else pd.Series(np.nan, index=df.index)
    score = score * 100 if score.max() <= 1 else score
    df["confidence"] = score.fillna(80).clip(0, 100).round().astype(int)
    return df[(df.account != "") & (df.wallet != "")].drop_duplicates(["account", "wallet"]).reset_index(drop=True)


# ---------- поиск связей ----------

def find_cross_links(df_bank: pd.DataFrame, df_crypto: pd.DataFrame, time_window_minutes: int = 60,
                     amount_tolerance: float = 0.05, bridge_df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Кандидаты на связь счёт - кошелёк, самые уверенные сверху. Ошибочное совпадение возможно всегда."""
    window = pd.Timedelta(minutes=time_window_minutes)
    bank = df_bank[df_bank.sender_account != df_bank.receiver_account].sort_values(["timestamp", "transaction_id"])
    if "risk_score" not in bank:
        bank = bank.assign(risk_score=0)
    coins = df_crypto[df_crypto.value_kzt.notna()].sort_values(["timestamp", "crypto_id"])
    b, c = bank.to_dict("records"), coins.to_dict("records")
    b_time, c_time = bank.timestamp.to_numpy("datetime64[ns]"), coins.timestamp.to_numpy("datetime64[ns]")
    sums = np.sort(bank.amount.to_numpy(float))
    found: list[dict[str, Any]] = []

    def between(times: np.ndarray, start: pd.Timestamp, end: pd.Timestamp) -> range:
        return range(np.searchsorted(times, np.datetime64(start, "ns"), "left"), np.searchsorted(times, np.datetime64(end, "ns"), "right"))

    def near(x: float, y: float) -> float:
        """1 при равных суммах, 0 на границе допуска, меньше 0 за ним."""
        gap = abs(x - y) / y
        return 1 - gap / amount_tolerance if amount_tolerance else (1.0 if gap == 0 else -1.0)

    def add(account: str, wallet: str, role: str, kind: str, score: float, cap: int, why: str,
            banks: list[dict], coins_: list[dict], minutes: float) -> None:
        found.append({"account": account, "wallet": wallet, "role": role, "kind": kind,
                      "link_confidence": int(round(max(0, min(score, cap)))), "explanation": why,
                      "bank_ids": tuple(r["transaction_id"] for r in banks), "crypto_ids": tuple(r["crypto_id"] for r in coins_),
                      "minutes": int(round(minutes)), "bank_amount": float(sum(r["amount"] for r in banks)),
                      "crypto_value": float(sum(r["value_kzt"] for r in coins_))})

    def base(value: float, total: float, minutes: float, risk: int, later: bool) -> float:
        """До 35 за сумму, до 25 за время, 10 за риск операции. Крипта раньше тенге встречается реже, поэтому время весит меньше."""
        closeness = max(0.0, 1 - abs(minutes) / time_window_minutes) if time_window_minutes else 1.0
        return 35 * near(value, total) + 25 * closeness * (1 if later else 0.6) + (10 if risk >= HIGH else 5 if risk >= MID else 0)

    def when(minutes: float) -> str:
        m = plural(int(round(abs(minutes))), "минуту", "минуты", "минут")
        return f"через {m}" if minutes >= 0 else f"за {m} до этого"

    outgoing: dict[str, list[dict]] = {}
    for r in b:
        outgoing.setdefault(r["sender_account"], []).append(r)

    def left(account: str, amount: float, start: pd.Timestamp, end: pd.Timestamp) -> bool:
        """Деньги к моменту крипто-перевода уже ушли со счёта дальше по банку: искать связь надо у следующего звена."""
        return any(start < f["timestamp"] <= end and MIN_RATIO <= f["amount"] / amount <= 1 for f in outgoing.get(account, []))

    # 1. Один банковский перевод и один крипто-перевод с близкой суммой.
    pairs = [(b[i], x) for x in c for i in between(b_time, x["timestamp"] - window, x["timestamp"] + window)
             if near(x["value_kzt"], b[i]["amount"]) >= 0
             and not left(b[i]["receiver_account"], b[i]["amount"], b[i]["timestamp"], x["timestamp"])]
    rivals_c, rivals_b = pd.Series([x["crypto_id"] for _, x in pairs]).value_counts(), pd.Series([r["transaction_id"] for r, _ in pairs]).value_counts()
    for r, x in pairs:
        minutes = (x["timestamp"] - r["timestamp"]).total_seconds() / 60
        rivals = max(rivals_c[x["crypto_id"]], rivals_b[r["transaction_id"]]) - 1
        low, high = r["amount"] * (1 - amount_tolerance), r["amount"] * (1 + amount_tolerance)
        common = int(np.searchsorted(sums, high, "right") - np.searchsorted(sums, low, "left"))
        score = base(x["value_kzt"], r["amount"], minutes, r["risk_score"], minutes >= 0)
        score += (20 if common <= 3 else 10) if not rivals else 0
        score += 5 if r["channel"] in ("web", "card", "atm") else 0
        cap = 45 if common > 10 else 65 if common > 3 else MAX_HEURISTIC      # частая сумма легко совпадёт случайно
        cap = min(cap, 55) if rivals else cap
        gap = abs(x["value_kzt"] - r["amount"]) / r["amount"]
        why = (f"банковский перевод {money(r['amount'])}, {when(minutes)} крипто-перевод на {money(x['value_kzt'])} "
               f"(разница {gap:.1%})")
        if rivals:
            why += f"; рядом есть ещё похожие переводы ({rivals}), связь неоднозначна"
        elif common > 3:
            why += f"; похожих сумм в банковском файле: {common}, совпадение может быть случайным"
        add(r["sender_account"], x["to_wallet"], "мог получить крипту", "сумма и время", score, cap, why, [r], [x], minutes)
        add(r["receiver_account"], x["from_wallet"], "мог отдать крипту", "сумма и время", score, cap, why, [r], [x], minutes)

    # 2. Несколько поступлений на счёт, затем один крипто-перевод на их общую сумму.
    incoming: dict[str, list[dict]] = {}
    for r in b:
        incoming.setdefault(r["receiver_account"], []).append(r)
    for x in c:
        recent = {b[i]["receiver_account"] for i in between(b_time, x["timestamp"] - window, x["timestamp"])}
        for a in sorted(recent):
            rows = [r for r in incoming[a] if pd.Timedelta(0) <= x["timestamp"] - r["timestamp"] <= pd.Timedelta(hours=FAN_HOURS)][-15:]
            best = max((rows[i:] for i in range(len(rows) - FAN_MIN + 1)),
                       key=lambda g: near(x["value_kzt"], sum(r["amount"] for r in g)), default=[])
            total = sum(r["amount"] for r in best)
            if (not best or total < FAN_SUM or near(x["value_kzt"], total) < 0
                    or left(a, total, best[-1]["timestamp"], x["timestamp"])):
                continue
            minutes = (x["timestamp"] - best[-1]["timestamp"]).total_seconds() / 60
            people, risky = len({r["sender_account"] for r in best}), min(r["risk_score"] for r in best)
            score = base(x["value_kzt"], total, minutes, risky, True) + (15 if risky >= MID else 0)
            why = (f"{plural(len(best), 'поступление', 'поступления', 'поступлений')} от {plural(people, 'счёта', 'счетов', 'счетов')} "
                   f"на {money(total)}, {when(minutes)} один крипто-перевод на {money(x['value_kzt'])}")
            add(a, x["to_wallet"], "мог вывести собранное", "веер: много переводов в один", score, 85 if risky >= MID else 45, why, best, [x], minutes)

    # 3. Один банковский перевод, затем несколько крипто-переводов одного кошелька на ту же сумму.
    for r in b:
        if r["amount"] < FAN_SUM:
            continue
        after = [c[i] for i in between(c_time, r["timestamp"], r["timestamp"] + window)]
        for side, account, role in (("to_wallet", r["sender_account"], "мог получить крипту"),
                                    ("from_wallet", r["receiver_account"], "мог отдать крипту")):
            for wallet in sorted({x[side] for x in after}):
                mine = [x for x in after if x[side] == wallet]
                best = max((mine[:i] for i in range(FAN_MIN, len(mine) + 1)),
                           key=lambda g: near(sum(x["value_kzt"] for x in g), r["amount"]), default=[])
                total = sum(x["value_kzt"] for x in best)
                if not best or near(total, r["amount"]) < 0 or left(r["receiver_account"], r["amount"], r["timestamp"], best[-1]["timestamp"]):
                    continue
                minutes = (best[-1]["timestamp"] - r["timestamp"]).total_seconds() / 60
                why = (f"банковский перевод {money(r['amount'])}, {when(minutes)} завершились "
                       f"{plural(len(best), 'крипто-перевод', 'крипто-перевода', 'крипто-переводов')} на {money(total)} вместе")
                add(account, wallet, role, "веер: один перевод на части",
                    base(total, r["amount"], minutes, r["risk_score"], True) + 15, 85, why, [r], best, minutes)

    return _combine(found, bridge_df, set(bank.sender_account) | set(bank.receiver_account))


def _combine(found: list[dict[str, Any]], bridge_df: pd.DataFrame | None, accounts: set[str]) -> pd.DataFrame:
    """Одна строка на пару счёт - кошелёк. Независимые повторы повышают уверенность, метка из файла её задаёт."""
    pairs: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for f in found:
        pairs.setdefault((f["account"], f["wallet"]), []).append(f)
    result = []
    for items in pairs.values():
        items.sort(key=lambda f: (-f["link_confidence"], f["bank_ids"]))
        used_b, used_c, kept = set(), set(), []
        for f in items:      # один и тот же перевод не считаем подтверждением дважды
            if not used_b & set(f["bank_ids"]) and not used_c & set(f["crypto_ids"]):
                kept.append(f)
                used_b |= set(f["bank_ids"])
                used_c |= set(f["crypto_ids"])
        row = dict(kept[0])
        if len(kept) > 1:
            row["link_confidence"] = max(row["link_confidence"], min(MAX_HEURISTIC, row["link_confidence"] + 10 * min(2, len(kept) - 1)))
            row["explanation"] += f"; пара совпала ещё {plural(len(kept) - 1, 'раз', 'раза', 'раз')}"
            for k in ("bank_ids", "crypto_ids"):
                row[k] = tuple(i for f in kept for i in f[k])
        result.append(row)
    if bridge_df is not None:
        by_pair = {(r["account"], r["wallet"]): r for r in result}
        for m in bridge_df.to_dict("records"):
            if m["account"] not in accounts:
                continue
            note = f"в файле меток указано «{m['relation']}»" if m["relation"] else "пара есть в файле меток"
            row = by_pair.get((m["account"], m["wallet"]))
            if row:
                row.update(kind="метка из файла", link_confidence=max(m["confidence"], row["link_confidence"]),
                           explanation=f"{note}; также {row['explanation']}")
            else:
                result.append({"account": m["account"], "wallet": m["wallet"], "role": "может быть связан", "kind": "метка из файла",
                               "link_confidence": m["confidence"], "explanation": note, "bank_ids": (), "crypto_ids": (),
                               "minutes": None, "bank_amount": None, "crypto_value": None})
    links = pd.DataFrame(result, columns=LINK_COLUMNS)
    return links.sort_values(["link_confidence", "account", "wallet"], ascending=[False, True, True]).reset_index(drop=True)


def cross_chain_boost(accounts: pd.DataFrame, links_df: pd.DataFrame) -> pd.DataFrame:
    """Надбавка к риску счёта только для показа на экране, до 15 баллов. В results.csv и скоринг не попадает."""
    strong = links_df[links_df.link_confidence >= MIN_CONFIDENCE].groupby("account").link_confidence.max()
    table = accounts.set_index("account").loc[lambda d: d.index.isin(strong.index), ["risk_score"]].copy()
    table["boost"] = (strong.reindex(table.index) * MAX_BOOST / 100).round().astype(int)
    table["with_boost"] = (table.risk_score + table.boost).clip(upper=100)
    return table.sort_values(["with_boost", "risk_score"], ascending=False).reset_index()


# ---------- граф ----------

def wallet_node(wallet: str) -> str:
    """Кошелёк в графе не спутается со счётом, даже если названия совпали."""
    return "wallet:" + wallet


def merge_into_graph(G_bank: nx.MultiDiGraph, df_crypto: pd.DataFrame, links_df: pd.DataFrame,
                     focus_account: str | None = None) -> nx.MultiDiGraph:
    """Копия графа с кошельками. Рёбра: kind = bank, crypto (перевод) или link (гипотеза).

    С focus_account остаётся только то, что не дальше 2 шагов от счёта, считая связи и крипто-переводы.
    """
    g = G_bank.copy()
    nx.set_node_attributes(g, "account", "kind")
    nx.set_edge_attributes(g, "bank", "kind")
    for x in links_df.to_dict("records"):
        if x["account"] in g:
            g.add_node(wallet_node(x["wallet"]), kind="wallet", label=x["wallet"])
            g.add_edge(x["account"], wallet_node(x["wallet"]), kind="link", **{k: x[k] for k in LINK_COLUMNS[2:] if k != "kind"}, link_kind=x["kind"])
    linked = {d["label"] for _, d in g.nodes(data=True) if d["kind"] == "wallet"}
    for x in df_crypto.to_dict("records"):
        if x["from_wallet"] in linked or x["to_wallet"] in linked:
            for w in (x["from_wallet"], x["to_wallet"]):
                g.add_node(wallet_node(w), kind="wallet", label=w)
            g.add_edge(wallet_node(x["from_wallet"]), wallet_node(x["to_wallet"]), kind="crypto", crypto_id=x["crypto_id"],
                       timestamp=x["timestamp"], value_kzt=x["value_kzt"], amount=x["amount"], asset=x["asset"])
    if focus_account is None or focus_account not in g:
        return g
    return g.subgraph(nx.ego_graph(g.to_undirected(as_view=True), focus_account, radius=2)).copy()


def account_summary(links_df: pd.DataFrame, account: str, limit: int = 5) -> list[dict[str, Any]]:
    """Связи счёта для ИИ-ассистента."""
    rows = links_df[(links_df.account == account) & (links_df.link_confidence >= MIN_CONFIDENCE)].head(limit)
    return [{"wallet": r.wallet, "role": r.role, "link_confidence": int(r.link_confidence), "explanation": r.explanation,
             "transaction_ids": list(r.bank_ids)[:15]} for r in rows.itertuples()]


# ---------- демо-данные ----------

DEMO_ROWS = [      # выдуманные кошельки и выдуманный курс 480 ₸; суммы подобраны под data/transactions.csv
    # Конец цепочки 18.11 (T000558) и цепочки 15.11 (T000438): крипта пришла на один и тот же кошелёк.
    ("2026-11-15 15:52:00", "DEMO-SELLER-1", "DEMO-MAIN", 677_000, "USDT"),
    ("2026-11-18 20:49:00", "DEMO-SELLER-2", "DEMO-MAIN", 568_000, "USDT"),
    # Дробление ACC0210 -> ACC0205 и сбор на ACC0137: много поступлений, один вывод.
    ("2026-11-06 16:44:00", "DEMO-EXCHANGE", "DEMO-DROP-1", 296_500, "USDT"),
    ("2026-11-25 14:26:00", "DEMO-EXCHANGE", "DEMO-DROP-2", 842_000, "USDT"),
    # Конец цепочки 28.11 (T000924): одна сумма ушла тремя частями.
    ("2026-11-28 21:04:00", "DEMO-SELLER-3", "DEMO-DROP-3", 230_000, "USDT"),
    ("2026-11-28 21:11:00", "DEMO-SELLER-3", "DEMO-DROP-3", 221_000, "USDT"),
    ("2026-11-28 21:19:00", "DEMO-SELLER-3", "DEMO-DROP-3", 219_500, "USDT"),
    ("2026-11-29 09:10:00", "DEMO-DROP-3", "DEMO-MAIN", 668_000, "USDT"),
    # Ловушки: та же сумма через 3 дня, частая мелкая сумма, перевод без суммы в тенге.
    ("2026-11-30 14:15:00", "DEMO-NOISE-1", "DEMO-NOISE-2", 639_000, "USDT"),
    ("2026-11-16 13:45:00", "DEMO-NOISE-3", "DEMO-NOISE-4", 5_000, "KZT_TEST"),
    ("2026-11-20 10:00:00", "DEMO-NOISE-2", "DEMO-NOISE-5", None, "ETH"),
    ("2026-11-03 04:15:00", "DEMO-NOISE-5", "DEMO-NOISE-1", 1_310_000, "BTC"),
    ("2026-11-12 23:30:00", "DEMO-NOISE-4", "DEMO-NOISE-3", 88_000, "USDT"),
]
DEMO_RATE = {"USDT": 480, "KZT_TEST": 1, "BTC": 45_000_000}


def make_demo_crypto_csv() -> bytes:
    """Синтетический второй CSV. Всегда одинаковый, реальных кошельков и курсов в нём нет."""
    lines = ["tx_hash,timestamp,from_wallet,to_wallet,amount,asset,value_kzt"]
    for i, (time, a, b, value, asset) in enumerate(DEMO_ROWS, 1):
        amount = round(value / DEMO_RATE[asset], 6) if value else 0.75
        lines.append(f"DEMO{i:04},{time},{a},{b},{amount},{asset},{value or ''}")
    return ("\n".join(lines) + "\n").encode()


def make_demo_bridge_csv() -> bytes:
    """Синтетический файл готовых меток."""
    return ("account_id,wallet_address,relation_type,confidence\nACC0177,DEMO-SELLER-2,учебная метка: счёт обменника,0.95\n"
            "ACC0093,DEMO-DROP-1,учебная метка: указан клиентом,0.8\n").encode()
