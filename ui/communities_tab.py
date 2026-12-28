"""Вкладка «Сообщества»: группы связанных счетов, их сводка и счета-мосты."""
from html import escape
import streamlit as st
from core.communities import (METHODS, NOTE, WEIGHTS, detect_communities, find_bridge_accounts, resolve_method, stability,
                              summarize_communities, to_undirected)
from core.config import HIGH
from core.explain import money, plural
from core.graph import bank_graph
from core.schemes import find_schemes
from ui.accounts_tab import CSS, MAX_ROWS
from ui.csv_export import to_csv
from ui.graph_tab import open_account, open_community

SCOPES = {"alerts": f"Подозрительные (риск от {HIGH})", "all": "Все переводы"}
STABLE = 0.7


@st.cache_data(show_spinner="Ищу сообщества")
def compute(tx, accounts, method, weight, resolution):
    g = bank_graph(tx)
    of, table = detect_communities(g, method, weight, resolution)
    bridges = find_bridge_accounts(to_undirected(g, weight), of, find_schemes(tx))
    used, _ = resolve_method(method)
    return of, table, summarize_communities(table, tx, accounts), bridges, stability(g, weight, resolution) if used == "louvain" else None


def schemes_inside(schemes, members):
    """Схемы, в которых не меньше половины счетов из этого сообщества."""
    found = {}
    for s in schemes:
        if 2 * len(s["accounts"] & members) >= len(s["accounts"]):
            found[s["title"]] = found.get(s["title"], 0) + 1
    return ", ".join(t.lower() + (f" ×{n}" if n > 1 else "") for t, n in found.items()) or "нет"


def summary_table(rows, inside):
    body = "".join(
        f"<tr><td>{r.community}</td><td style='white-space:nowrap'>{plural(r.accounts, 'счёт', 'счёта', 'счетов')}</td>"
        f"<td>{r.transactions}<br><small>наружу: {r.outside_transactions}</small></td><td style='white-space:nowrap'>{money(r.volume)}</td>"
        f"<td>{r.high_risk} из {r.accounts} ({r.high_risk_share:.0%})</td><td>{r.mean_risk:.0f} / {r.max_risk}</td>"
        f"<td>{escape(inside[r.community])}</td></tr>" for r in rows.itertuples())
    return (f"{CSS}<table class='acc'><tr><th>№</th><th>Размер</th><th>Переводов внутри</th><th>Объём внутри</th>"
            f"<th>Высокий риск</th><th>Риск: средний / максимум</th><th>Схемы внутри</th></tr>{body}</table>")


def bridge_table(rows, scores):
    body = "".join(
        f"<tr><td>{escape(r.account)}</td><td>{scores[r.account]}</td><td>{r.community}</td>"
        f"<td>{', '.join(map(str, r.other_communities)) or 'нет'}</td><td>{r.schemes}</td></tr>" for r in rows.itertuples())
    return (f"{CSS}<table class='acc'><tr><th>Счёт</th><th>Риск</th><th>Своё сообщество</th><th>Связан с сообществами</th>"
            f"<th>Участвует в схемах</th></tr>{body}</table>")


def render(tx, accounts):
    """Возвращает результат для вкладки «Граф» или None, если искать не в чем."""
    st.markdown(f":orange-background[**{NOTE}**]")
    st.caption("Бонусный модуль. Риск-скор и results.csv от этих настроек не меняются.")
    c = st.columns(3)
    scope = c[0].radio("Какие операции брать", list(SCOPES), format_func=SCOPES.get, key="comm_scope")
    method = c[1].selectbox("Алгоритм", list(METHODS), format_func=METHODS.get, key="comm_method",
                            help="Louvain и Greedy modularity ищут плотные группы. Связные островки: группы, между которыми нет ни одного перевода.")
    dense = method != "components"
    weight = c[2].selectbox("Сила связи", list(WEIGHTS), format_func=WEIGHTS.get, key="comm_weight", disabled=not dense)
    c = st.columns(3)
    smallest = c[0].slider("Счетов в сообществе, не меньше", 2, 20, 3, key="comm_min")
    resolution = c[1].slider("Подробность деления", 0.5, 2.0, 1.0, 0.1, key="comm_resolution", disabled=not dense,
                             help="Больше: сообщества мельче. Меньше: крупнее.")
    used = tx[tx.risk_score >= HIGH] if scope == "alerts" else tx
    if used.empty:
        st.info("Подозрительных операций нет, искать сообщества не в чем. Выберите «Все переводы».")
        return None
    _, note = resolve_method(method)
    if note:
        st.warning(note)
    of, table, summary, bridges, stable = compute(used, accounts[["account", "risk_score"]], method, weight, resolution)
    members = {r.community: set(r.members) for r in table.itertuples()}
    schemes = find_schemes(tx)
    inside = {n: schemes_inside(schemes, m) for n, m in members.items()}
    shown = summary[summary.accounts >= smallest]

    c = st.columns(4)
    c[0].metric("Счетов в анализе", len(of))
    c[1].metric("Сообществ", len(shown), help=f"От {smallest} счетов. Всего найдено: {len(summary)}.")
    c[2].metric("Счетов-мостов", int((bridges.other_communities.map(len) > 0).sum()))
    if stable is not None:
        c[3].metric("Повторяемость", f"{stable:.0%}", help="Алгоритм запущен 10 раз с разным началом. 100%: группы всегда одинаковы.")
        if stable < STABLE:
            st.warning("Группы неустойчивы: при повторном запуске алгоритм делит эти счета иначе. Не делайте выводов по составу группы. "
                       "Надёжнее искать по подозрительным операциям.")
    sizes = {n: len(m) for n, m in members.items()}
    high = dict(zip(summary.community, summary.high_risk))
    result = {"of": of, "sizes": sizes, "order": list(summary.community), "bridges": {r.account: r for r in bridges.itertuples()}, "tx": used,
              "key": f"{scope}-{method}-{weight}-{resolution}", "note": NOTE,
              "name": lambda n: f"Сообщество {n}: {plural(sizes[n], 'счёт', 'счёта', 'счетов')}, высокий риск у {high[n]}"}
    if shown.empty:
        st.info("Сообществ такого размера нет. Уменьшите минимальное число счетов.")
        return result

    with st.container(height=min(520, 100 + 64 * len(shown))):
        st.html(summary_table(shown.head(MAX_ROWS), inside))
    c = st.columns([2, 1, 1])
    number = c[0].selectbox("Открыть на графе", list(shown.community), format_func=result["name"], key="comm_pick")
    c[1].write("")
    c[1].write("")
    opened = c[1].button("Показать сообщество на графе", key="comm_open", type="primary")
    c[2].write("")
    c[2].write("")
    c[2].download_button("Скачать сводку (CSV)", to_csv(
        ["Сообщество", "Счетов", "Переводов внутри", "Объём внутри, ₸", "Переводов наружу", "Счетов с высоким риском", "Средний риск",
         "Максимальный риск", "Схемы внутри", "Счета"],
        [(r.community, r.accounts, r.transactions, round(r.volume), r.outside_transactions, r.high_risk, round(r.mean_risk), r.max_risk,
          inside[r.community], ", ".join(sorted(members[r.community]))) for r in shown.itertuples()]),
        "communities.csv", "text/csv", key="comm_csv")
    if opened:
        open_community(number)
        st.success(f"Сообщество {number} открыто на вкладке «Граф».")

    st.markdown("**Счета-мосты**")
    st.caption("Переводят деньги счетам из разных сообществ или участвуют сразу в нескольких схемах. Мостом может быть и обычный магазин.")
    scores = dict(zip(accounts.account, accounts.risk_score))
    if 2 * len(bridges) > len(of) > 20:      # когда мосты почти все, список ничего не выделяет
        st.write(f"Между сообществами переводят {len(bridges)} из {len(of)} счетов, это обычная картина для всех переводов. "
                 "Ниже только счета, которые участвуют в нескольких схемах.")
        bridges = bridges[bridges.schemes >= 2]
    if bridges.empty:
        st.write("Таких счетов нет.")
        return result
    with st.container(height=min(420, 100 + 46 * len(bridges))):
        st.html(bridge_table(bridges.head(MAX_ROWS), scores))
    c = st.columns([2, 1, 1])
    account = c[0].selectbox("Открыть счёт-мост", list(bridges.account), format_func=lambda a: f"{a} · риск {scores[a]}", key="bridge_pick")
    c[1].write("")
    c[1].write("")
    if c[1].button("Показать связи счёта", key="bridge_open"):
        open_account(account)
        st.success(f"Счёт {account} открыт на вкладке «Граф».")
    return result
