"""Блокчейн-модуль: загрузка, поиск связей, граф, независимость от скоринга."""
import io
import json
import pandas as pd
import pytest
from core import ai_assistant as ai
from core import crypto_module as cm
from core.graph import account_view, add_wallets, bank_graph, scheme_view, summarize_account
from core.io import load_csv
from core.llm_client import load_config
from core.schemes import find_schemes
from core.scoring import score_all

tx, accounts = score_all(load_csv("data/transactions.csv"))
HEAD = "tx_hash,timestamp,from_wallet,to_wallet,amount,asset,value_kzt\n"


def load(text, **options):
    return cm.load_and_validate_crypto_csv(io.BytesIO(text.encode() if isinstance(text, str) else text), **options)


def links(*rows, **options):
    return cm.find_cross_links(tx, load(HEAD + "\n".join(rows)).df, **options)


DEMO = load(cm.make_demo_crypto_csv())
FOUND = cm.find_cross_links(tx, DEMO.df)


# ---------- загрузка ----------

@pytest.mark.parametrize("bad", [b"", b"\x89PNG\r\n\x00\xff", b"a,b\n1,2", HEAD, HEAD + "x,вчера,A,B,1,USDT,1", HEAD + "x,2026-11-01,A,B,-5,USDT,1",
                                 HEAD + "x,2026-11-01,A,A,5,USDT,1", HEAD + "x,2026-11-01,,B,5,USDT,1", HEAD + "x,2026-11-01,A,B,inf,USDT,1"])
def test_broken_file_gives_clear_error(bad):
    with pytest.raises(ValueError, match="[А-Яа-я]"):
        load(bad)


def test_bank_file_in_wrong_field():
    with pytest.raises(ValueError, match="банковских"):
        load(open("data/transactions.csv", "rb").read())


def test_bad_rows_are_skipped_and_counted():
    data = load(HEAD + "a,2026-11-01 10:00:00,A,B,5,USDT,100\nb,не дата,A,B,5,USDT,100\nc,2026-11-01 11:00:00,A,B,ноль,USDT,100")
    assert data.metrics["transfers"] == 1 and any("Пропущены" in w and "2" in w for w in data.warnings)


def test_synonyms_ids_and_values():
    text = "Sender Wallet;receiver-wallet;Date;Quantity;Currency;usd_or_kzt_value\nA;B;2026-11-01T10:00:00Z;1 000,5;usdt;500 000\nA;B;2026-11-01T10:00:00Z;1 000,5;usdt;500 001"
    a, b = load(text).df, load(text).df
    assert a.equals(b) and a.crypto_id.is_unique and a.crypto_id.str.startswith("CX").all()
    assert a.amount[0] == 1000.5 and a.asset[0] == "USDT" and set(a.value_kzt) == {500000, 500001}
    assert a.timestamp[0] == pd.Timestamp("2026-11-01 15:00:00")                          # UTC -> время Казахстана
    assert load(text, value_currency="USD").df.value_kzt.isna().all()                     # курс не угадываем
    assert load(text, value_currency="USD", usd_rate=2).df.value_kzt.max() == 1000002
    assert load("timestamp,from_wallet,to_wallet,amount,asset\n2026-11-01,A,B,700,KZT_TEST").df.value_kzt[0] == 700


# ---------- поиск связей ----------

def test_match_inside_window():
    found = links("c1,2026-11-18 20:49:00,W1,W2,1,USDT,568000")               # T000558: 570 300 в 20:37
    pairs = {(r.account, r.wallet): r for r in found.itertuples()}
    assert set(pairs) == {("ACC0197", "W2"), ("ACC0177", "W1")}
    best = pairs["ACC0197", "W2"]
    assert best.bank_ids == ("T000558",) and best.crypto_ids == ("c1",) and 70 <= best.link_confidence <= cm.MAX_HEURISTIC
    assert "570" in best.explanation and "11 минут" in best.explanation
    assert cm.find_cross_links(tx, load(HEAD + "c1,2026-11-18 20:49:00,W1,W2,1,USDT,568000").df, time_window_minutes=10).empty


@pytest.mark.parametrize("row", ["c1,2026-11-22 20:49:00,W1,W2,1,USDT,570300",       # та же сумма через 4 дня
                                 "c1,2026-11-14 20:30:00,W1,W2,1,USDT,570300",       # за 4 дня до этого
                                 "c1,2026-11-18 20:49:00,W1,W2,1,USDT,640000",       # другая сумма
                                 "c1,2026-11-18 20:49:00,W1,W2,1,ETH,"])             # сумма в тенге неизвестна
def test_no_false_match(row):
    assert links(row).empty


def test_common_amount_stays_weak():
    found = links("c1,2026-11-16 13:45:00,W1,W2,5000,KZT_TEST,5000")
    assert len(found) and found.link_confidence.max() < cm.MIN_CONFIDENCE


def test_money_already_moved_on():
    found = links("c1,2026-11-15 15:52:00,W1,W2,1,USDT,677000")
    assert set(found.account) == {"ACC0216", "ACC0060"}                       # последнее звено, а не предыдущие


def test_fans():
    kinds = {(r.account, r.wallet): r for r in FOUND.itertuples()}
    many_in = kinds["ACC0137", "DEMO-DROP-2"]
    assert many_in.bank_ids == ("T000808", "T000809", "T000810") and "веер" in many_in.kind
    parts = kinds["ACC0192", "DEMO-DROP-3"]
    assert parts.bank_ids == ("T000924",) and len(parts.crypto_ids) == 3


def test_bridge_file():
    bridge = cm.load_bridge_csv(io.BytesIO(cm.make_demo_bridge_csv()))
    found = {(r.account, r.wallet): r for r in cm.find_cross_links(tx, DEMO.df, bridge_df=bridge).itertuples()}
    assert found["ACC0177", "DEMO-SELLER-2"].link_confidence == 95 and "метка" in found["ACC0177", "DEMO-SELLER-2"].explanation
    assert found["ACC0093", "DEMO-DROP-1"].bank_ids == ()
    with pytest.raises(ValueError):
        cm.load_bridge_csv(io.BytesIO(b"a,b\n1,2"))


# ---------- изоляция от ядра, граф, ассистент ----------

def test_core_is_untouched():
    before = tx.copy(deep=True)
    cm.find_cross_links(tx, DEMO.df)
    boosted = cm.cross_chain_boost(accounts, FOUND)
    assert tx.equals(before) and (boosted.with_boost >= boosted.risk_score).all() and boosted.boost.max() <= cm.MAX_BOOST
    saved = pd.read_csv("results.csv")
    assert dict(saved.values.tolist()) == dict(zip(tx.transaction_id, tx.risk_score))


def test_graph():
    bank = bank_graph(tx)
    g = cm.merge_into_graph(bank, DEMO.df, FOUND)
    assert "wallet:DEMO-MAIN" in g and "wallet:DEMO-MAIN" not in bank
    assert {d["kind"] for *_, d in g.edges(data=True)} == {"bank", "crypto", "link"}
    near = cm.merge_into_graph(bank, DEMO.df, FOUND, focus_account="ACC0197")
    assert {"wallet:DEMO-MAIN", "wallet:DEMO-SELLER-1"} <= set(near) and "wallet:DEMO-DROP-1" not in near

    one = add_wallets(account_view(tx, accounts, "ACC0197"), near, hops=1)
    assert [w["label"] for w in one["wallets"]] == ["DEMO-MAIN"] and one["links"][0]["text"] == "гипотеза 87"
    chain = next(s for s in find_schemes(tx) if s["id"] == "CHAIN-T000552")
    view = {**scheme_view(chain, accounts), "center": "ACC0141"}
    add_wallets(view, g, {r["transaction_id"] for r in chain["rows"]})
    assert {(x["a"], x["b"]) for x in view["links"]} == {("ACC0197", "wallet:DEMO-MAIN"), ("ACC0177", "wallet:DEMO-SELLER-2")}
    ids = {w["id"] for w in view["wallets"]}
    assert all(e["a"] in ids and e["b"] in ids for e in view["crypto"])
    json.dumps(view)


def test_assistant_gets_hypotheses(monkeypatch):
    def context(crypto):
        return ai.build_account_context("ACC0197", tx, accounts.set_index("account").loc["ACC0197"].to_dict(),
                                        summarize_account(tx, "ACC0197", find_schemes(tx)), crypto)
    c = context(cm.account_summary(FOUND, "ACC0197"))
    assert "crypto" not in context([]) and ai.risk_hash(c) != ai.risk_hash(context([]))
    assert "DEMO-MAIN" not in json.dumps(ai.anonymize(c)) and "КОШЕЛЁК-1" in json.dumps(ai.anonymize(c), ensure_ascii=False)
    off = load_config({})
    text = ai.generate_account_brief(c, off).text
    assert "Гипотеза: возможная связь с кошельком DEMO-MAIN" in text and "T000558" in text
    assert "DEMO-MAIN" in ai.answer_followup_question("Есть ли кошелёк?", c, [], off).text

    on = load_config({"LLM_PROVIDER": "openai", "LLM_API_KEY": "x"})
    say = lambda text: monkeypatch.setattr(ai, "complete", lambda *a: json.dumps({"theses": [{"text": text, "transaction_ids": ["T000558"]}]}))
    say("Возможная связь с КОШЕЛЁК-1: совпали сумма и время.")
    assert "DEMO-MAIN" in ai.generate_account_brief(c, on).theses[0].text
    for bad in ("КОШЕЛЁК-1 принадлежит владельцу счёта.", "Возможная связь с КОШЕЛЁК-7."):
        say(bad)
        assert ai.generate_account_brief(c, on).source == "template"
