"""Вкладка «Граф»: готовые схемы и связи одного счёта."""
from pathlib import Path
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from core.explain import money, plural
from core.crypto_module import MIN_CONFIDENCE, NOTE, merge_into_graph
from core.graph import account_view, add_wallets, bank_graph, community_view, scheme_view
from core.schemes import find_schemes
from ui import assistant_panel, report_panel

draw = components.declare_component("trace_graph", path=str(Path(__file__).parent / "graph_component"))
SCHEMES, ACCOUNT, COMMUNITY = "Найденные схемы", "Связи счёта", "Сообщества"
SHOW = {"main": "Главные связи", "risk": "Только с риском", "all": "Все"}


def duration(rows):
    minutes = int((rows[-1]["timestamp"] - rows[0]["timestamp"]).total_seconds() // 60)
    h, m = divmod(minutes, 60)
    return " ".join(x for x in (f"{h} ч" if h else "", f"{m} мин" if m or not h else "") if x)


def scheme_name(s):
    rows, first = s["rows"], s["rows"][0]
    if s["kind"] == "CHAIN":
        who = f"{first['sender_account']} → … → {rows[-1]['receiver_account']}"
    elif s["kind"] == "FANIN_DRAIN":
        who = rows[-1]["sender_account"]
    elif s["kind"] == "STRUCT":
        who = f"{first['sender_account']} → {first['receiver_account']}"
    else:
        who = first["sender_account"]
    return f"{s['title']}: {who}, {first['timestamp']:%d.%m}"


def open_account(acc):
    st.session_state.graph_mode, st.session_state.graph_account = ACCOUNT, acc


def open_scheme(scheme_id):
    st.session_state.graph_mode, st.session_state.graph_scheme = SCHEMES, scheme_id


def open_community(number):
    st.session_state.graph_mode, st.session_state.graph_community = COMMUNITY, number


def toggle_flag(acc):
    st.session_state.flagged ^= {acc}


def wallet_panel(node, crypto):
    """Карточка кошелька: переводы и счета, с которыми он мог быть связан."""
    wallet, links = node["label"], crypto["links"]
    rows = crypto["data"].df
    mine = rows[(rows.from_wallet == wallet) | (rows.to_wallet == wallet)]
    st.markdown(f"**Кошелёк** `{wallet.replace('`', '')}` · {plural(len(mine), 'крипто-перевод', 'крипто-перевода', 'крипто-переводов')} (учебные данные)")
    st.markdown(f":orange-background[**{NOTE}**]")
    found = links[(links.wallet == wallet) & (links.link_confidence >= MIN_CONFIDENCE)]
    if found.empty:
        st.write("Прямых совпадений с банковскими счетами нет: кошелёк показан, потому что переводил крипту связанному кошельку.")
    for n, x in enumerate(found.itertuples()):
        st.markdown(f"- **{assistant_panel.plain(x.account)}** {x.role}, уверенность {x.link_confidence} из 100: "
                    + assistant_panel.plain(x.explanation))
        st.button(f"Показать связи счёта {x.account}", key=f"wallet-open-{n}", on_click=open_account, args=(x.account,))
    if len(found.account.unique()) > 1:
        st.caption("К кошельку ведёт несколько счетов. Это может быть общий получатель, а может быть кошелёк биржи или обменника.")


def account_panel(acc, tx, accounts, schemes, crypto, groups=None, current=None):
    row = accounts.set_index("account").loc[acc]
    st.markdown(f"**{acc}** · риск {row.risk_score} из 100 ({row.risk_level})")
    st.write(row.reasons)
    buttons = st.columns(4)
    marked = acc in st.session_state.flagged
    buttons[0].button("Снять отметку" if marked else "Отметить для проверки", key="flag", on_click=toggle_flag, args=(acc,))
    if st.session_state.graph_mode != ACCOUNT or acc != st.session_state.graph_account:
        buttons[1].button("Показать связи счёта", key="open", on_click=open_account, args=(acc,))
    if buttons[3].button("Отчёт по счёту", key="report-open"):
        st.session_state.report_account = None if st.session_state.get("report_account") == acc else acc
    if st.session_state.get("report_account") == acc:
        report_panel.render(acc, tx, accounts, schemes, crypto, "graph")
    for s in schemes:
        if acc in s["accounts"] and s["id"] != current:
            st.button(f"Открыть схему. {scheme_name(s)}", key="to-" + s["id"], on_click=open_scheme, args=(s["id"],))
    if groups and acc in groups["of"]:
        number, bridge = groups["of"][acc], groups["bridges"].get(acc)
        size = groups["sizes"][number]
        if bridge and bridge.other_communities:
            st.caption(f"Мост: счёт из сообщества {number}, есть переводы с сообществами: {', '.join(map(str, bridge.other_communities))}.")
        if size > 1 and not (st.session_state.graph_mode == COMMUNITY and st.session_state.graph_community == number):
            st.button(f"Открыть сообщество {number} ({plural(size, 'счёт', 'счёта', 'счетов')})", key="to-community",
                      on_click=open_community, args=(number,))
    assistant_panel.render(acc, tx, accounts, schemes, crypto, buttons[2])


def render(tx, accounts, crypto=None, groups=None):
    schemes = find_schemes(tx)
    assistant_panel.reset_if_new_data(tx)
    by_id = {s["id"]: s for s in schemes}
    state = st.session_state
    # При загрузке другого файла прежний выбор может не существовать.
    if state.get("graph_scheme") not in by_id:
        state.pop("graph_scheme", None)
    if state.get("graph_account") not in set(accounts.account):
        state.pop("graph_account", None)

    numbers = [n for n in groups["order"] if groups["sizes"][n] > 1] if groups else []
    if state.get("graph_community") not in numbers:
        state.pop("graph_community", None)

    mode = st.radio("Что показать", [SCHEMES, ACCOUNT, COMMUNITY], key="graph_mode", horizontal=True)
    if mode == SCHEMES:
        if not schemes:
            st.info("Схем в этом файле не найдено. Откройте «Связи счёта», чтобы посмотреть переводы.")
            return
        sid = st.selectbox(f"Схема (найдено: {len(schemes)})", list(by_id), key="graph_scheme",
                           format_func=lambda i: scheme_name(by_id[i]))
        s = by_id[sid]
        rows = s["rows"]
        st.markdown(f"**{s['title']}** · {plural(len(rows), 'перевод', 'перевода', 'переводов')} · "
                    f"{plural(len(s['accounts']), 'счёт', 'счёта', 'счетов')} · {duration(rows)} · "
                    f"крупнейший перевод {money(max(r['amount'] for r in rows))}")
        view, key = scheme_view(s, accounts), sid
        ends = [a for r in rows for a in (r["sender_account"], r["receiver_account"])]
        default = view["center"] = max(view["nodes"], key=lambda n: (ends.count(n["id"]), n["score"]))["id"]
    elif mode == COMMUNITY:
        if not numbers:
            st.info("Сообществ не найдено. Измените настройки на вкладке «Сообщества».")
            return
        number = st.selectbox(f"Сообщество (найдено: {len(numbers)})", numbers, key="graph_community", format_func=groups["name"])
        st.caption(groups["note"] + ". Цвет карточки: сообщество, рамка и число: риск счёта.")
        view = community_view(groups["tx"], accounts, groups["of"], number, set(groups["bridges"]))
        default, key = view["center"], f"community-{groups['key']}-{number}"
        members = {a for a, n in groups["of"].items() if n == number}
        table = groups["tx"][groups["tx"].sender_account.isin(members) & groups["tx"].receiver_account.isin(members)]
    else:
        scores = dict(zip(accounts.account, accounts.risk_score))
        c = st.columns([2, 1, 2])
        acc = c[0].selectbox("Счёт", list(accounts.account), key="graph_account",
                             format_func=lambda a: f"{a} · риск {scores[a]}")
        hops = c[1].radio("Шагов", [1, 2], key="graph_hops", horizontal=True)
        show = c[2].radio("Показать", list(SHOW), key="graph_show", horizontal=True, format_func=SHOW.get)
        st.caption("Слева счета, откуда пришли деньги, справа куда они ушли. "
                   "На втором шаге видны только переводы, подходящие по времени.")
        view, default, key = account_view(tx, accounts, acc, hops, show), acc, f"{acc}-{hops}-{show}"

    if crypto and len(crypto["links"]) and mode != COMMUNITY:
        view.setdefault("center", default)
        if st.checkbox("Показать кошельки", value=True, key="graph_wallets", help=NOTE):
            merged = merge_into_graph(bank_graph(tx), crypto["data"].df, crypto["links"], acc if mode == ACCOUNT else None)
            add_wallets(view, merged, {r["transaction_id"] for r in rows} if mode == SCHEMES else None, 2 if mode == SCHEMES else hops)
            if not view["wallets"]:
                st.caption("Для этой схемы или счёта связей с кошельками не найдено.")
    picked = draw(data=view, key="graph-" + key, default=None)
    wallets = {w["id"]: w for w in view.get("wallets", [])}
    with st.container(border=True):
        if picked in wallets:
            wallet_panel(wallets[picked], crypto)
        else:
            picked = picked if picked in {n["id"] for n in view["nodes"]} else default
            account_panel(picked, tx, accounts, schemes, crypto, groups, sid if mode == SCHEMES else None)
    if state.flagged:
        st.info("Отмечены для проверки: " + ", ".join(sorted(state.flagged)))
    assistant_panel.render_report()

    if mode == SCHEMES:
        table = pd.DataFrame(rows)
    elif mode == ACCOUNT:
        table = tx[(tx.sender_account == acc) | (tx.receiver_account == acc)]
    names = {"transaction_id": "Операция", "timestamp": "Время", "sender_account": "Отправитель",
             "receiver_account": "Получатель", "amount": "Сумма, ₸", "risk_score": "Риск", "reasons": "Причины"}
    st.dataframe(table[list(names)].rename(columns=names), hide_index=True)
