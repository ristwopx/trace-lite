import streamlit as st
from core.io import load_csv
from core.scoring import score_all
from core.graph import find_chains, figure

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
flagged = st.session_state.setdefault("flagged", set())
t1, t2, t3, t4 = st.tabs(["Транзакции", "Счета", "Граф", "Цепочки"])
with t1:
    st.dataframe(tx.sort_values(["risk_score", "amount"], ascending=False), hide_index=True)
with t2:
    st.dataframe(accounts, hide_index=True)
with t3:
    acc = st.selectbox("Счёт", accounts.account)
    row = accounts.set_index("account").loc[acc]
    st.write(f"Риск {row.risk_score} ({row.risk_level}). {row.reasons}")
    if st.button("Отметить для проверки"):
        flagged.add(acc)
    if flagged:
        st.info("Отмечены для проверки: " + ", ".join(sorted(flagged)))
    st.plotly_chart(figure(tx, accounts, acc, st.radio("Шагов от счёта", [1, 2], horizontal=True)))
with t4:
    for c in find_chains(df):
        path = " → ".join([c[0]["sender_account"]] + [x["receiver_account"] for x in c])
        st.write(f"**{c[0]['timestamp']:%d.%m %H:%M}**: {path} ({c[0]['amount']:,} → {c[-1]['amount']:,} ₸)")
