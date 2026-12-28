import streamlit as st
from core.io import load_csv
from core.schemes import find_schemes
from core.scoring import score_all
from ui import accounts_tab, communities_tab, crypto_tab, graph_tab, quality_tab, report_panel, transactions_tab

st.set_page_config(page_title="TRACE Lite", layout="wide")
st.title("TRACE Lite")
st.caption("Помощник аналитика. Скор показывает, что проверить первым, и не является выводом о вине.")

file = st.file_uploader("CSV с транзакциями (без файла открыт демо-набор)", type="csv")
try:
    df = load_csv(file if file else "data/transactions.csv")
    tx, accounts = st.cache_data(score_all)(df)
except ValueError as e:
    st.error(str(e))
    st.stop()

m = st.columns(4)
m[0].metric("Транзакций", len(tx))
m[1].metric("Счетов", len(accounts))
m[2].metric("Сумма, ₸", f"{tx.amount.sum():,.0f}".replace(",", " "))
m[3].metric("Тревог (скор ≥ 70)", int((tx.risk_score >= 70).sum()))
st.session_state.setdefault("flagged", set())
t1, t2, t3, t4, t5, t6 = st.tabs(["Транзакции", "Счета", "Граф", "Сообщества", "Крипто", "Качество"])
with t1:
    transactions_tab.render(tx)
with t2:
    report_place = st.container()
    accounts_tab.render(accounts, report_place)
with t4:                                   # сообщества и крипто раньше графа: он использует их результаты
    groups = communities_tab.render(tx, accounts)
with t5:
    crypto = crypto_tab.render(tx, accounts)
with t3:
    graph_tab.render(tx, accounts, crypto, groups)
with t6:
    quality_tab.render(tx, file)
if st.session_state.get("acc_report"):     # отчёту нужны связи с кошельками и готовые справки
    with report_place:
        report_panel.render(st.session_state.acc_report, tx, accounts, find_schemes(tx), crypto, "accounts")
