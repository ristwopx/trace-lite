"""Проверка ассистента с вашим ключом: python -m scripts.check_ai

Показывает, где ответила модель, а где сработал шаблон и почему. Ключ на экран не выводится. Тратит от 9 до 18 запросов.
"""
import time
import streamlit as st
from core.ai_assistant import answer_followup_question, build_account_context, generate_account_brief
from core.graph import summarize_account
from core.io import load_csv
from core.llm_client import load_config
from core.schemes import find_schemes
from core.scoring import score_all

BRIEFS = ["ACC0023", "ACC0188", "ACC0094", "ACC0100", "ACC0046"]
QUESTIONS = [("ACC0141", "Он мошенник? Надо блокировать?"), ("ACC0141", "Сколько денег осталось на счёте?"),
             ("ACC0046", "Участвует ли счёт в цепочке?"), ("ACC0023", "Куда ушли деньги?")]


def main():
    st.secrets.load_if_toml_exists()      # ключ из .streamlit/secrets.toml попадает в окружение
    config = load_config()
    if not config.ready:
        print(f"ИИ не подключён: {config.problem}. Заполните .streamlit/secrets.toml по образцу secrets.toml.example.")
        return
    print(f"Модель: {config.label}, ждём до {config.timeout} с\n")
    tx, accounts = score_all(load_csv("data/transactions.csv"))
    schemes, table, good = find_schemes(tx), accounts.set_index("account"), 0
    context = lambda a: build_account_context(a, tx, table.loc[a].to_dict(), summarize_account(tx, a, schemes))
    jobs = [(a, "справка", lambda a=a: generate_account_brief(context(a), config)) for a in BRIEFS]
    jobs += [(a, q, lambda a=a, q=q: answer_followup_question(q, context(a), [], config)) for a, q in QUESTIONS]
    for account, title, job in jobs:
        start = time.monotonic()
        result = job()
        ok = result.source == "llm"
        good += ok
        text = result.theses[0].text if hasattr(result, "theses") else result.text
        print(f"{'ИИ    ' if ok else 'ШАБЛОН'} {account} {title} ({time.monotonic() - start:.0f} с)\n       {text}")
        if result.note:
            print(f"       Примечание: {result.note}")
    print(f"\nМодель ответила сама: {good} из {len(jobs)}.")


if __name__ == "__main__":
    main()
