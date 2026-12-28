"""Вкладка «Счета»: оценка каждого счёта и все её причины целиком."""
from html import escape
import streamlit as st

LEVELS = ["Все", "высокий", "средний", "низкий"]
COLOR = {"высокий": "#c4311f", "средний": "#a86400", "низкий": "#5f7285"}
MAX_ROWS = 500
CSS = """<style>
.acc { width:100%; border-collapse:collapse }
.acc th, .acc td { text-align:left; vertical-align:top; padding:10px 12px; border:0; border-bottom:1px solid rgba(128,128,128,.25) }
.acc th { font-weight:600 } .acc td:first-child { font-weight:600; white-space:nowrap }
.acc span { color:#fff; border-radius:5px; padding:2px 8px; white-space:nowrap; font-weight:600 }
.acc ul { margin:0; padding-left:18px } .acc li { margin:0 0 2px }
</style>"""


def table(rows):
    body = "".join(
        f"<tr><td>{escape(r.account)}</td>"
        f"<td><span style='background:{COLOR[r.risk_level]}'>{r.risk_score} · {r.risk_level}</span></td>"
        f"<td><ul>{''.join(f'<li>{escape(w)}</li>' for w in r.reasons.split('; '))}</ul></td></tr>"
        for r in rows.itertuples())
    return f"{CSS}<table class='acc'><tr><th>Счёт</th><th>Риск</th><th>Почему такая оценка</th></tr>{body}</table>"


def render(accounts, report):
    """report: место под списком, его заполнит панель отчёта, когда будут готовы данные других вкладок."""
    st.caption("Риск 0 значит, что ни одно правило не сработало. Причины показывают, что проверено у этого счёта.")
    c = st.columns([1, 2])
    query = c[0].text_input("Найти счёт", placeholder="Например, ACC0100", key="acc_query").strip()
    level = c[1].radio("Уровень риска", LEVELS, horizontal=True, key="acc_level")
    rows = accounts
    if query:
        rows = rows[rows.account.str.contains(query, case=False, regex=False)]
    if level != "Все":
        rows = rows[rows.risk_level == level]
    if st.session_state.get("acc_report") not in set(rows.account):      # счёт скрыт фильтром или из другого файла
        st.session_state.pop("acc_report", None)
    if rows.empty:
        st.info("Таких счетов нет. Измените поиск или уровень риска.")
        return
    st.write(f"Показано счетов: {min(len(rows), MAX_ROWS)} из {len(accounts)}")
    with st.container(height=600):
        st.html(table(rows.head(MAX_ROWS)))
    with report:
        st.selectbox("Отчёт по счёту", list(rows.account), index=None, placeholder="Выберите счёт", key="acc_report",
                     help="PDF с графом и причинами или CSV со всеми операциями.")
