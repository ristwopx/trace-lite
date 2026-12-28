"""Панель «Отчёт по счёту»: выбор формата и скачивание. Одинакова на вкладках «Счета» и «Граф»."""
import streamlit as st
from core.ai_assistant import generate_fallback_brief, risk_hash
from core.graph import bank_graph
from core.report_export import (MAX_PDF_ROWS, ReportError, account_transactions, build_account_csv_report, build_account_pdf_report,
                                render_account_graph_png, report_name)
from ui.assistant_panel import account_context


@st.cache_data(max_entries=50, show_spinner="Собираю PDF")
def make_pdf(acc, key, _tx, _accounts, _context, _rows, _brief):
    """key: отпечаток данных счёта и справки. Пока он тот же, PDF заново не собирается."""
    picture = render_account_graph_png(bank_graph(_tx), acc, dict(zip(_accounts.account, _accounts.risk_score)))
    return build_account_pdf_report(acc, _context, _rows, picture, _brief)


def render(acc, tx, accounts, schemes, crypto, place):
    context, rows = account_context(acc, tx, accounts, schemes, crypto), account_transactions(acc, tx)
    ready = st.session_state.ai_briefs.get((acc, risk_hash(context)))      # справка, которую аналитик уже получил
    brief = ready or generate_fallback_brief(context)
    with st.container(border=True):
        kind = st.radio(f"Формат отчёта по счёту {acc}", ["PDF", "CSV"], horizontal=True, key=f"report-kind-{place}")
        if kind == "CSV":
            st.caption(f"Показатели счёта и все его операции: {len(rows)}.")
            data, mime = build_account_csv_report(acc, rows, context), "text/csv"
        else:
            source = "от ИИ" if brief.source == "llm" else "по шаблону"
            st.caption(f"Причины, граф, до {MAX_PDF_ROWS} главных операций и черновик справки {source}.")
            try:
                data, mime = make_pdf(acc, f"{risk_hash(context)}-{hash(brief)}", tx, accounts, context, rows, brief), "application/pdf"
            except ReportError as e:
                st.warning(str(e))
                return
        st.download_button(f"Скачать отчёт ({kind})", data, report_name(acc, kind.lower()), mime, key=f"report-file-{place}", type="primary")
