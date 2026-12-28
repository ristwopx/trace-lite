"""Вкладка «Крипто»: второй CSV, поиск возможных связей счетов с кошельками."""
import io
from html import escape
import streamlit as st
from core.crypto_module import (MAX_BOOST, NOTE, cross_chain_boost, find_cross_links, load_and_validate_crypto_csv,
                                load_bridge_csv, make_demo_bridge_csv, make_demo_crypto_csv)
from core.explain import money
from ui.accounts_tab import CSS, MAX_ROWS
from ui.graph_tab import open_account


def use_demo(on):
    st.session_state.crypto_demo = on


def show_metrics(m):
    c = st.columns(4)
    c[0].metric("Крипто-переводов", m["transfers"])
    c[1].metric("Кошельков", m["wallets"])
    c[2].metric("Объём", money(m["volume_kzt"]))
    c[3].metric("Период", f"{m['start']:%d.%m} – {m['end']:%d.%m}")


def links_table(links, scores):
    """Каждое объяснение видно целиком. Значения из файлов экранируем."""
    body = "".join(
        f"<tr><td><span style='background:#0a7a78'>{x.link_confidence} из 100</span></td>"
        f"<td>{escape(x.account)}<br><small>риск {scores[x.account]}</small></td><td style='overflow-wrap:anywhere'>{escape(x.wallet)}</td>"
        f"<td>Счёт {escape(x.role)}: {escape(x.explanation)}."
        + (f"<br><small>Банк: {escape(', '.join(x.bank_ids))}. Крипто: {escape(', '.join(x.crypto_ids))}.</small>" if x.bank_ids else "") + "</td></tr>"
        for x in links.itertuples())
    return f"{CSS}<table class='acc'><tr><th>Уверенность</th><th>Счёт</th><th>Кошелёк</th><th>Почему заподозрили</th></tr>{body}</table>"


def show_links(links, scores, shown):
    with st.container(height=min(600, 90 + 78 * len(links))):
        st.html(links_table(links.head(MAX_ROWS), scores))
    if len(links) > MAX_ROWS:
        st.caption(f"Показаны первые {MAX_ROWS} связей. Поднимите порог уверенности, чтобы сузить список.")
    c = st.columns([2, 1])
    pick = c[0].selectbox("Открыть счёт на графе", list(dict.fromkeys(links.account)), key="crypto_pick",
                          format_func=lambda a: f"{a} · риск {scores[a]}")
    c[1].write("")
    c[1].write("")
    if c[1].button("Показать", key="crypto_open"):
        open_account(pick)
        shown.success(f"Счёт {pick} открыт на вкладке «Граф».")


def render(tx, accounts):
    """Возвращает {"data": CryptoData, "links": таблица} для графа и ассистента или None."""
    state = st.session_state
    st.markdown(f":orange-background[**{NOTE}**]")
    st.caption("Бонусный модуль. Загружайте только учебные данные. Риск-скор и results.csv от этой вкладки не меняются.")
    c = st.columns(2)
    file = c[0].file_uploader("CSV с крипто-переводами", type="csv", key="crypto_file",
                              help="Нужны колонки timestamp, from_wallet, to_wallet, amount. Полезны tx_hash, asset и value_kzt.")
    bridge_file = c[1].file_uploader("Готовые метки счёт – кошелёк (необязательно)", type="csv", key="bridge_file",
                                     help="Колонки account_id, wallet_address, relation_type, confidence.")
    demo = state.get("crypto_demo", False) and not file
    if not file:
        b = st.columns([1, 2])
        b[0].button("Убрать демо-файл" if demo else "Загрузить синтетический демо-файл", key="crypto_demo_button",
                    type="secondary" if demo else "primary", on_click=use_demo, args=(not demo,))
        labels = demo and b[1].checkbox("Добавить демо-метки", key="crypto_demo_labels")
    if not file and not demo:
        st.info("Второй файл не загружен. Остальные вкладки работают как обычно.")
        return None

    with st.expander("Настройки поиска", expanded=True):
        c = st.columns(3)
        window = c[0].slider("Окно времени, минут", 10, 240, 60, 10, key="crypto_window")
        tolerance = c[1].slider("Допуск по сумме, %", 1, 10, 5, key="crypto_tolerance")
        confidence = c[2].slider("Показывать уверенность от", 0, 100, 50, 5, key="crypto_confidence")
        c = st.columns(3)
        currency = c[0].radio("Колонка usd_or_kzt_value указана в", ["KZT", "USD"], horizontal=True, key="crypto_currency",
                              format_func={"KZT": "тенге", "USD": "долларах"}.get)
        rate = c[1].number_input("Курс доллара, ₸ (0: не пересчитывать)", 0.0, 10_000.0, 0.0, 1.0, key="crypto_rate")
    try:
        data = load_and_validate_crypto_csv(io.BytesIO(make_demo_crypto_csv()) if demo else file, currency, rate or None)
    except ValueError as e:
        st.error(str(e))
        return None
    bridge = None
    try:
        if bridge_file or (demo and labels):
            bridge = load_bridge_csv(bridge_file or io.BytesIO(make_demo_bridge_csv()))
            alien = int((~bridge.account.isin(accounts.account)).sum())
            if alien:
                st.warning(f"Меток для счетов, которых нет в банковском файле: {alien}. Они пропущены.")
    except ValueError as e:
        st.error(str(e))
    if demo:
        st.caption("Демо-файл выдуман и подобран под набор организаторов: он показывает работу модуля, а не настоящую находку.")
    show_metrics(data.metrics)
    for w in data.warnings:
        st.warning(w)

    links = st.cache_data(find_cross_links)(tx, data.df, window, tolerance / 100, bridge)
    good = links[links.link_confidence >= confidence]
    st.markdown(f"**Возможные связи: {len(good)}**" + (f" · слабее порога скрыто: {len(links) - len(good)}" if len(links) > len(good) else ""))
    scores = dict(zip(accounts.account, accounts.risk_score))
    if good.empty:
        st.info("Связей с такой уверенностью нет. Увеличьте окно времени или снизьте порог уверенности.")
    else:
        show_links(good, scores, st.container())
        if st.toggle(f"Надбавка к риску счёта, до +{MAX_BOOST} (только на этом экране)", value=False, key="cross_chain_boost"):
            boosted = cross_chain_boost(accounts, good).rename(columns={
                "account": "Счёт", "risk_score": "Риск", "boost": "Надбавка", "with_boost": "Риск с надбавкой"})
            st.dataframe(boosted, hide_index=True)
            st.caption("В results.csv, на графе и в справках остаётся исходный риск.")
    return {"data": data, "links": links}
