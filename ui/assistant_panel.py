"""Панель «ИИ-ассистент» под карточкой счёта: справка, уточняющие вопросы и отчёт."""
import re
from dataclasses import replace
from pathlib import Path
import streamlit as st
import streamlit.components.v1 as components
from core.ai_assistant import (DISCLAIMER, anonymize, answer_followup_question, build_account_context,
                               generate_account_brief, risk_hash)
from core.crypto_module import account_summary
from core.graph import summarize_account
from core.llm_client import load_config
from ui.csv_export import to_csv

copy_button = components.declare_component("trace_copy", path=str(Path(__file__).parent / "copy_component"))


def plain(text):
    """Текст модели показываем как текст: разметка, картинки и ссылки в нём не сработают."""
    return re.sub(r"([\\`*_\[\]<>$#|~:])", r"\\\1", text)


def limited(config):
    """После лимита обращений за сессию ассистент переходит на шаблон."""
    if config.ready and st.session_state.setdefault("ai_calls", 0) >= config.max_calls:
        return replace(config, problem="исчерпан лимит обращений к ИИ на эту сессию")
    return config


def spend(config):
    if config.ready:
        st.session_state.ai_calls += 1


def reset_if_new_data(tx):
    """Справки по прошлому файлу к новому не относятся."""
    mark = hash((tuple(tx.transaction_id), tuple(tx.risk_score), float(tx.amount.sum())))
    if st.session_state.get("ai_data") != mark:
        st.session_state.update(ai_data=mark, ai_briefs={}, ai_chats={}, ai_report={})


def show_brief(brief):
    with st.container(border=True):
        st.markdown(f":orange-background[**{DISCLAIMER}**]")
        if brief.source == "llm":
            st.caption(f"Текст: {plain(brief.model)}. Номера операций и суммы сверены с данными. {brief.note}")
        else:
            st.caption(f"Собрано по шаблону без ИИ. Причина: {brief.note}.")
        st.markdown(f"**Счёт {plain(brief.account)}: риск {brief.score} из 100 ({brief.level})**")
        st.markdown("**Что заметно**\n" + "\n".join(
            f"- {plain(t.text)}" + (f"  \n  `{', '.join(t.transaction_ids)}`" if t.transaction_ids else "") for t in brief.theses))
        parts = [(t, i) for t, i in (("Возможные обычные причины", brief.ordinary), ("Что проверить", brief.checks),
                                     ("Чего не хватает", brief.missing)) if i]
        for col, (title, items) in zip(st.columns(len(parts)), parts):
            col.markdown(f"**{title}**\n" + "\n".join(f"- {plain(i)}" for i in items))
        if brief.transaction_ids:
            st.markdown(f"**Использованные операции ({len(brief.transaction_ids)}):** `{', '.join(brief.transaction_ids)}`")
        c = st.columns(3)
        with c[0]:
            copy_button(text=brief.text, key="copy-brief", default=None)
        added = st.session_state.ai_report.get(brief.account) == brief
        if c[1].button("Добавлено в отчёт" if added else "Добавить в отчёт", key="to-report", disabled=added):
            st.session_state.ai_report[brief.account] = brief
            st.rerun()


def show_chat(context, key, config):
    history = st.session_state.ai_chats.setdefault(key, [])
    for m in history:
        with st.chat_message(m["role"]):
            st.markdown(plain(m["content"]) + (f"  \n`{', '.join(m['ids'])}`" if m.get("ids") else ""))
            if m["role"] == "assistant":
                st.caption(DISCLAIMER + (f". Ответ по шаблону: {m['note']}" if m.get("note") else ""))
    with st.form("ai-question", clear_on_submit=True):
        question = st.text_input("Уточнить по этому счёту", max_chars=300, placeholder="Например: куда ушли деньги?")
        asked = st.form_submit_button("Спросить")
    if asked and question.strip():
        with st.spinner("Ищу ответ в данных счёта"):
            answer = answer_followup_question(question, context, history, config)
        spend(config)
        history += [{"role": "user", "content": question.strip()},
                    {"role": "assistant", "content": answer.text, "ids": answer.transaction_ids, "note": answer.note}]
        st.rerun()


def account_context(acc, tx, accounts, schemes, crypto):
    """Один и тот же контекст счёта для ассистента и отчёта."""
    return build_account_context(acc, tx, accounts.set_index("account").loc[acc].to_dict(), summarize_account(tx, acc, schemes),
                                 account_summary(crypto["links"], acc) if crypto else None)


def render(acc, tx, accounts, schemes, crypto, slot):
    """slot: место для кнопки рядом с другими действиями счёта."""
    config, briefs = limited(load_config()), st.session_state.ai_briefs
    context = account_context(acc, tx, accounts, schemes, crypto)
    key = (acc, risk_hash(context))               # тот же счёт с тем же риском повторно токены не тратит
    brief = briefs.get(key)
    retry = brief is not None and brief.source == "template" and config.ready
    label = "Повторить запрос к ИИ" if retry else "Объясни этот счёт"
    if slot.button(label, type="primary", key="explain", disabled=brief is not None and not retry):
        with st.spinner("Готовлю справку, с ИИ это может занять до минуты"):
            briefs[key] = generate_account_brief(context, config)
        spend(config)
        st.rerun()
    if brief is None:
        return
    show_brief(brief)
    show_chat(context, key, config)
    with st.expander("Какие данные видит ИИ"):
        st.caption("Только обезличенные данные: признаки и главные операции. Номера счетов заменены обозначениями." if config.ready else
                   "Сейчас ИИ не подключён, и данные никуда не отправляются. Так выглядел бы запрос.")
        st.json(anonymize(context), expanded=1)


def report_csv(report):
    return to_csv(["Счёт", "Риск", "Уровень", "Справка", "Операции", "Источник"],
                  [(b.account, b.score, b.level, b.text, ", ".join(b.transaction_ids), "ИИ" if b.source == "llm" else "шаблон")
                   for b in report.values()])


def render_report():
    report = st.session_state.ai_report
    if not report:
        return
    with st.container(border=True):
        st.markdown("**Сводный отчёт, справки по счетам:** " + plain(", ".join(report)))
        c = st.columns(3)
        c[0].download_button("Скачать сводный отчёт (CSV)", report_csv(report), "trace_report.csv", "text/csv", key="report-file")
        if c[1].button("Очистить сводный отчёт", key="report-clear"):
            report.clear()
            st.rerun()
