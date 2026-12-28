"""Вкладка «Транзакции»: подозрительные операции с причинами и вся загруженная таблица."""
from html import escape
import streamlit as st
from core.config import HIGH, MID
from core.explain import money
from ui.accounts_tab import COLOR, CSS, MAX_ROWS


def table(rows):
    body = "".join(
        f"<tr><td>{escape(r.transaction_id)}</td>"
        f"<td><span style='background:{COLOR[r.risk_level]}'>{r.risk_score} · {r.risk_level}</span></td>"
        f"<td><ul>{''.join(f'<li>{escape(w)}</li>' for w in r.reasons.split('; '))}</ul></td>"
        f"<td style='white-space:nowrap'>{money(r.amount)}<br><small>{r.timestamp:%d.%m.%Y %H:%M}</small></td>"
        f"<td>{escape(r.sender_account)} → {escape(r.receiver_account)}<br><small>{escape(r.city)}, {escape(r.channel)}</small></td></tr>"
        for r in rows.itertuples())
    return (f"{CSS}<table class='acc'><tr><th>Операция</th><th>Риск</th><th>Почему такая оценка</th><th>Сумма и время</th>"
            f"<th>Откуда и куда</th></tr>{body}</table>")


def render(tx):
    tx = tx.sort_values(["risk_score", "amount"], ascending=False)
    risky, middle = tx[tx.risk_score >= HIGH], tx[(tx.risk_score >= MID) & (tx.risk_score < HIGH)]
    views = {"risk": f"Подозрительные ({len(risky)})", "mid": f"Средний риск ({len(middle)})", "all": f"Все операции ({len(tx)})"}
    view = st.radio("Показать", list(views), format_func=views.get, horizontal=True, key="tx_view")
    if view == "all":
        names = {"transaction_id": "Операция", "risk_score": "Риск", "risk_level": "Уровень", "timestamp": "Время", "sender_account": "Отправитель",
                 "receiver_account": "Получатель", "amount": "Сумма, ₸", "channel": "Канал", "city": "Город",
                 "sender_account_age_days": "Возраст счёта, дней", "reasons": "Причины"}
        st.dataframe(tx[list(names)].rename(columns=names), hide_index=True)
        return
    rows = risky if view == "risk" else middle
    if rows.empty:
        st.info("Таких операций не найдено. Откройте «Все операции», чтобы посмотреть таблицу.")
        return
    st.caption(f"Сначала самые рискованные. Тревога начинается с {HIGH} баллов. Это повод проверить операцию, а не вывод о человеке."
               if view == "risk" else f"От {MID} до {HIGH - 1} баллов: необычный признак есть, но для тревоги этого мало.")
    with st.container(height=600):
        st.html(table(rows.head(MAX_ROWS)))
    if len(rows) > MAX_ROWS:
        st.caption(f"Показаны первые {MAX_ROWS} операций.")
