"""ИИ-ассистент на 8 выдуманных операциях. В сеть тесты не ходят."""
import json
import pandas as pd
import pytest
import requests
from core import ai_assistant as ai, llm_client
from core.graph import summarize_account
from core.schemes import find_schemes
from core.scoring import score_all

ROWS = [("T900001", "10:00", "ACC9001", "ACC9002", 600000, "mobile", 900), ("T900002", "10:20", "ACC9002", "ACC9003", 580000, "mobile", 9),
        ("T900003", "10:45", "ACC9003", "ACC9004", 560000, "mobile", 12), ("T900004", "11:05", "ACC9004", "ACC9005", 545000, "atm", 15),
        ("T900005", "12:00", "ACC9001", "ACC9006", 5000, "card", 900), ("T900006", "13:00", "ACC9006", "ACC9007", 7000, "web", 400),
        ("T900007", "14:00", "ACC9001", "ACC9007", 6000, "card", 900), ("T900008", "15:00", "ACC9007", "ACC9006", 3000, "web", 300)]
df = pd.DataFrame([(i, pd.Timestamp(f"2026-11-02 {t}"), a, b, s, ch, "Актобе", age) for i, t, a, b, s, ch, age in ROWS],
                  columns=["transaction_id", "timestamp", "sender_account", "receiver_account", "amount", "channel", "city", "sender_account_age_days"])
tx, accounts = score_all(df)
READY = llm_client.load_config({"LLM_PROVIDER": "openai", "LLM_API_KEY": "sk-test-secret", "LLM_RETRIES": "1"})
OFF = llm_client.load_config({"LLM_PROVIDER": "openai"})


def context(account="ACC9002"):
    return ai.build_account_context(account, tx, accounts.set_index("account").loc[account].to_dict(),
                                    summarize_account(tx, account, find_schemes(tx)))


def model_says(monkeypatch, answer):
    sent = []
    def fake(system, messages, config):
        sent.append(system + json.dumps(messages, ensure_ascii=False))
        return answer if isinstance(answer, str) else json.dumps(answer, ensure_ascii=False)
    monkeypatch.setattr(ai, "complete", fake)
    return sent


def thesis(text, *ids):
    return {"theses": [{"text": text, "transaction_ids": list(ids)}]}


def test_context_matches_scoring_and_is_limited():
    c = context()
    assert c["risk_score"] == accounts.set_index("account").risk_score["ACC9002"] >= 70
    assert {t["transaction_id"] for t in c["transactions"]} == {"T900001", "T900002"}
    many = pd.concat([df.iloc[[5]].assign(transaction_id=f"T91{i:04}", timestamp=df.timestamp[5] + pd.Timedelta(days=i)) for i in range(40)])
    big_tx, big_acc = score_all(many)
    big = ai.build_account_context("ACC9006", big_tx, big_acc.set_index("account").loc["ACC9006"].to_dict(),
                                   summarize_account(big_tx, "ACC9006", []))
    assert len(big["transactions"]) == ai.MAX_TRANSACTIONS and big["transactions_total"] == 40


def test_fallback_without_key(monkeypatch):
    monkeypatch.setattr(requests, "post", lambda *a, **k: pytest.fail("без ключа запросов быть не должно"))
    for account in accounts.account:
        c = context(account)
        brief = ai.generate_account_brief(c, OFF)
        assert brief == ai.generate_account_brief(c, OFF) and brief.source == "template" and "ключ" in brief.note
        assert brief.text.startswith(ai.DISCLAIMER) and "Что заметно:" in brief.text and "Что проверить:" in brief.text
        assert set(brief.transaction_ids) <= set(df.transaction_id) and not ai.BANNED.search(brief.text)
        if c["signals"]:
            assert all(t.transaction_ids for t in brief.theses)


def test_model_never_sees_account_numbers(monkeypatch):
    sent = model_says(monkeypatch, thesis("СЧЁТ-0 переслал 580 000 ₸ через 20 минут.", "T900001", "T900002"))
    brief = ai.generate_account_brief(context(), READY)
    assert "ACC9" not in sent[0] and "sk-test" not in sent[0]
    assert brief.source == "llm" and brief.theses[0].text.startswith("ACC9002") and brief.transaction_ids == ["T900001", "T900002"]
    assert brief.text.startswith(ai.DISCLAIMER)


@pytest.mark.parametrize("bad", [
    thesis("Есть ещё один перевод.", "T999999"),                        # придуманный ID
    thesis("Операция T999999 подозрительна.", "T900001"),               # придуманный ID в тексте
    thesis("Счёт переслал 777 000 ₸.", "T900002"),                      # придуманная сумма
    thesis("Деньги ушли на СЧЁТ-99.", "T900002"),                       # придуманный счёт
    thesis("Владелец мошенник, счёт надо заблокировать.", "T900002"),   # обвинение
    thesis("Счёт выглядит странно."),                                   # нет ссылки на операцию
    {"theses": "текст"}, {}, "не JSON", "[1, 2]"])
def test_bad_model_answer_becomes_template(monkeypatch, bad):
    model_says(monkeypatch, bad)
    brief = ai.generate_account_brief(context(), READY)
    assert brief.source == "template" and brief.note and set(brief.transaction_ids) <= set(df.transaction_id)


def test_only_bad_thesis_is_dropped(monkeypatch):
    good = thesis("Почти всё переслано за 20 минут.", "T900002")["theses"]
    model_says(monkeypatch, "```json\n" + json.dumps({"theses": good + thesis("Ещё перевод.", "T999999")["theses"]}) + "\n```")
    brief = ai.generate_account_brief(context(), READY)
    assert brief.source == "llm" and len(brief.theses) == 1 and "отбросила 1 тезис" in brief.note


def test_followup(monkeypatch):
    c = context()
    assert "ACC9003" in ai.answer_followup_question("Куда ушли деньги?", c, [], OFF).text
    assert "ACC9001" in ai.answer_followup_question("Откуда пришли деньги?", c, [], OFF).text
    assert ai.answer_followup_question("Что с T900002?", c, [], OFF).transaction_ids == ("T900002",)
    for question in ("Какая погода?", "Что с T999999?"):
        assert ai.NO_DATA in ai.answer_followup_question(question, c, [], OFF).text
    guilt = ai.answer_followup_question("Он мошенник?", c, [], OFF)
    assert "не доказывает" in guilt.text and sorted(guilt.transaction_ids) == ["T900001", "T900002"]      # без повторов

    sent = model_says(monkeypatch, {"answer": "Деньги ушли на СЧЁТ-0.", "transaction_ids": ["T900002"]})
    history = [{"role": "user", "content": "Кто такой ACC9001?"}, {"role": "assistant", "content": "Отправитель ACC9001, 2026-11-02 10:00."}]
    answer = ai.answer_followup_question("ACC9002, ИИН 000000000000, +7 000 000 00 00, a@b.kz, ACC7777?", c, history, READY)
    assert answer.source == "llm" and "ACC9002" in answer.text
    assert not any(x in sent[0] for x in ("ACC9", "ACC7777", "000000000000", "000 000 00", "a@b.kz")) and "2026-11-02 10:00" in sent[0]
    model_says(monkeypatch, {"answer": "Ещё была T999999.", "transaction_ids": []})
    assert ai.answer_followup_question("Куда ушли деньги?", c, [], READY).source == "template"


class Reply:
    def __init__(self, status, data=None, headers=None):
        self.status_code, self.data, self.headers = status, data, headers or {}
    def json(self):
        if self.data is None:
            raise ValueError
        return self.data


@pytest.mark.parametrize("provider,data,header", [
    ("openai", {"choices": [{"message": {"content": "ок"}}]}, "Authorization"),
    ("gemini", {"candidates": [{"content": {"parts": [{"text": "ок"}]}}]}, "x-goog-api-key"),
    ("anthropic", {"content": [{"type": "thinking", "thinking": "…"}, {"type": "text", "text": "ок"}]}, "x-api-key")])
def test_providers_and_retry(monkeypatch, provider, data, header):
    calls, replies = [], [Reply(429, headers={"Retry-After": "0"}), Reply(200, data)]
    monkeypatch.setattr(requests, "post", lambda url, **k: calls.append((url, k)) or replies.pop(0))
    config = llm_client.load_config({"LLM_PROVIDER": provider, "LLM_API_KEY": "секрет"})
    assert llm_client.complete("правила", [{"role": "user", "content": "вопрос"}], config) == "ок"
    assert len(calls) == 2 and header in calls[0][1]["headers"] and "секрет" not in calls[0][0] + repr(config)


@pytest.mark.parametrize("reply,calls_expected,word", [
    (Reply(401), 1, "ключ"), (Reply(429), 2, "лимит"), (Reply(503), 2, "недоступен"), (Reply(200), 1, "неожиданный"),
    (requests.ReadTimeout("sk-test-secret"), 1, "вовремя"), (requests.ConnectTimeout("sk-test-secret"), 2, "связи"), (requests.ConnectionError("sk-test-secret"), 2, "связи")])
def test_provider_failure_gives_template(monkeypatch, reply, calls_expected, word):
    calls = []
    def post(*a, **k):
        calls.append(1)
        if isinstance(reply, Exception):
            raise reply
        return reply
    monkeypatch.setattr(requests, "post", post)
    monkeypatch.setattr(llm_client.time, "sleep", lambda s: None)
    brief = ai.generate_account_brief(context(), READY)
    assert brief.source == "template" and word in brief.note and "sk-test" not in brief.note and len(calls) == calls_expected


# ---------- замечания рецензента: хорошие ответы модели не должны уходить в шаблон ----------

@pytest.mark.parametrize("account,text", [
    ("ACC9006", "СЧЁТ-0 не входит в найденные схемы."), ("ACC9006", "Счёт не участвует ни в одной цепочке посредников."),
    ("ACC9001", "Входящих переводов у счёта нет."), ("ACC9005", "Счёт только получает деньги и ничего не отправлял."),
    ("ACC9006", "Правила риска не сработали."), ("ACC9002", "Связей с криптокошельками в данных нет.")])
def test_honest_no_without_ids_is_accepted(monkeypatch, account, text):
    model_says(monkeypatch, {"answer": text, "transaction_ids": []})
    assert ai.answer_followup_question("?", context(account), [], READY).source == "llm"


@pytest.mark.parametrize("account,text", [
    ("ACC9002", "СЧЁТ-0 не входит в найденные схемы."), ("ACC9002", "Входящих переводов у счёта нет."),      # неправда: и схема, и переводы есть
    ("ACC9002", "Правила риска не сработали."), ("ACC9006", "Счёт не входит в схемы, но отправил 40 переводов."),
    ("ACC9002", "Всё в порядке."), ("ACC9002", "Не вижу ничего странного.")])
def test_false_or_empty_no_is_rejected(monkeypatch, account, text):
    model_says(monkeypatch, {"answer": text, "transaction_ids": []})
    assert ai.answer_followup_question("?", context(account), [], READY).source == "template"


def replies(monkeypatch, *answers):
    asked, queue = [], [json.dumps(a, ensure_ascii=False) for a in answers]
    monkeypatch.setattr(ai, "complete", lambda system, messages, config: asked.append(messages) or queue.pop(0))
    return asked


def test_model_gets_one_chance_to_fix_answer(monkeypatch):
    bad = {"answer": "Скор не доказывает виновность, блокировать счёт нельзя.", "transaction_ids": ["T900002"]}
    good = {"answer": "Скор ничего не доказывает. Решение принимает человек.", "transaction_ids": ["T900002"]}
    asked = replies(monkeypatch, bad, good)
    answer = ai.answer_followup_question("Он мошенник? Надо блокировать?", context(), [], READY)
    assert answer.source == "llm" and "Решение принимает человек" in answer.text
    assert len(asked) == 2 and "обвинительное слово" in asked[1][-1]["content"] and not ai.BANNED.search(answer.text)

    asked = replies(monkeypatch, thesis("Получил 600 000 ₸, осталось 20 000 ₸.", "T900001"), thesis("Получил 600 000 ₸.", "T900001"))
    assert ai.generate_account_brief(context(), READY).source == "llm" and "числ" in asked[1][-1]["content"]

    asked = replies(monkeypatch, bad, bad, good)      # третьей попытки нет
    assert ai.answer_followup_question("Он мошенник?", context(), [], READY).source == "template" and len(asked) == 2


def test_prompt_and_limits():
    for word in ("мошенничество", "блокировать", "баланса в данных нет"):
        assert word in ai.SYSTEM_PROMPT
    assert READY.timeout == 40


def test_big_number_without_currency_is_checked(monkeypatch):
    model_says(monkeypatch, thesis("Счёт переслал 777 000 через 20 минут.", "T900002"))
    assert ai.generate_account_brief(context(), READY).source == "template"


def test_gemini_retries_without_thinking_setting(monkeypatch):
    sent, queue = [], [Reply(400), Reply(200, {"candidates": [{"content": {"parts": [{"text": "ок"}]}}]})]
    monkeypatch.setattr(requests, "post", lambda url, json, **k: sent.append("thinkingConfig" in str(json)) or queue.pop(0))
    config = llm_client.load_config({"LLM_PROVIDER": "gemini", "LLM_API_KEY": "x"})
    assert llm_client.complete("п", [{"role": "user", "content": "в"}], config) == "ок" and sent == [True, False]
