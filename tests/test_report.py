"""Отчёт по счёту: PDF и CSV на выдуманных операциях, пустые данные, кириллица, независимость от results.csv."""
import csv
import io
from pathlib import Path
import networkx as nx
import pandas as pd
import pytest
from core import report_export as rep
from core.ai_assistant import DISCLAIMER, Brief, Thesis, build_account_context, generate_fallback_brief
from core.graph import bank_graph, summarize_account
from core.schemes import find_schemes
from core.scoring import score_all

df = pd.DataFrame([(f"T90{i:04}", pd.Timestamp("2026-11-02 10:00") + pd.Timedelta(minutes=20 * i), a, b, amount, "mobile", "Актобе", age)
                   for i, (a, b, amount, age) in enumerate([("ACC9001", "ACC9002", 600000, 900), ("ACC9002", "ACC9003", 580000, 9),
                                                            ("ACC9003", "ACC9004", 560000, 12)] + [("ACC9005", "ACC9002", 1000 + k, 50) for k in range(40)])],
                  columns=["transaction_id", "timestamp", "sender_account", "receiver_account", "amount", "channel", "city", "sender_account_age_days"])
tx, accounts = score_all(df)
RISK = dict(zip(accounts.account, accounts.risk_score))


def parts(account, data=tx):
    c = build_account_context(account, tx, accounts.set_index("account").loc[account].to_dict(), summarize_account(tx, account, find_schemes(tx)))
    return c, rep.account_transactions(account, data)


def read(pdf):
    pypdf = pytest.importorskip("pypdf")
    pages = pypdf.PdfReader(io.BytesIO(pdf)).pages
    return len(pages), " ".join(" ".join(p.extract_text() for p in pages).split())


def test_pdf():
    c, rows = parts("ACC9002")
    png = rep.render_account_graph_png(bank_graph(tx), "ACC9002", RISK)
    assert png.startswith(b"\x89PNG") and len(png) > 5000
    pdf = rep.build_account_pdf_report("ACC9002", c, rows, png, generate_fallback_brief(c))
    assert pdf.startswith(b"%PDF-") and b"DejaVuSans" in pdf
    pages, text = read(pdf)
    assert 1 <= pages <= 3 and DISCLAIMER in text and "Транзит" in text and "₸" in text and "T900001" in text
    assert f"Показаны {rep.MAX_PDF_ROWS} операций из {len(rows)}" in text


def test_pdf_uses_ai_draft():
    c, rows = parts("ACC9002")
    brief = Brief("ACC9002", 100, "высокий", (Thesis("Деньги <b>быстро</b> ушли & дальше", ("T900001",)),), (), (), (), "llm", "gemini / test")
    _, text = read(rep.build_account_pdf_report("ACC9002", c, rows, None, brief))
    assert "Деньги <b>быстро</b> ушли & дальше" in text and "gemini / test" in text      # текст модели показан как текст


@pytest.mark.parametrize("png", [None, b"", b"not a picture"])
def test_pdf_without_picture_rows_and_draft(png):
    c, rows = parts("ACC9002")
    pages, text = read(rep.build_account_pdf_report("ACC9002", c, rows.iloc[:0], png, None))
    assert pages == 1 and "Картинку графа построить не удалось" in text and "Операций по счёту нет" in text


def test_graph_without_links(tmp_path):
    g = nx.MultiDiGraph()
    g.add_node("A")
    assert rep.render_account_graph_png(g, "A", {}) is None and rep.render_account_graph_png(g, "нет такого", {}) is None
    for hops in (1, 2):
        path = tmp_path / f"{hops}.png"
        assert rep.render_account_graph_png(bank_graph(tx), "ACC9003", RISK, hops, path) == path.read_bytes()


def test_csv():
    c, rows = parts("ACC9002")
    data = rep.build_account_csv_report("ACC9002", rows, c)
    assert data.startswith(b"\xef\xbb\xbf")
    lines = list(csv.reader(io.StringIO(data.decode("utf-8-sig"))))
    head = lines.index(rep.TX_COLUMNS)
    facts = dict(lines[1:head - 1])
    assert facts["Счёт"] == "ACC9002" and facts["Риск-скор"] == str(RISK["ACC9002"]) and facts["Важно"] == DISCLAIMER and "Причина 1" in facts
    table = lines[head + 1:]
    assert len(table) == len(rows) == 42 and {r[0]: int(r[7]) for r in table} == dict(zip(rows.transaction_id, rows.risk_score))
    assert {r[2] for r in table} == {"входящая", "исходящая"} and "ACC9002" not in {r[3] for r in table}
    empty = rep.build_account_csv_report("ACC9002", rows.iloc[:0], c).decode("utf-8-sig")
    assert empty.rstrip().endswith("risk_score")
    risky = rows.head(1).assign(counterparty="=HYPERLINK(1)")
    assert "'=HYPERLINK(1)" in rep.build_account_csv_report("ACC9002", risky, c).decode("utf-8-sig")


def test_file_names_and_results_untouched():
    assert rep.report_name("ACC0042", "pdf") == "report_ACC0042.pdf"
    assert rep.report_name("../results", "csv") == "report__results.csv"
    before = Path("results.csv").read_bytes()
    test_csv()
    test_pdf()
    assert Path("results.csv").read_bytes() == before


def test_no_font_gives_clear_message(monkeypatch):
    rep.pdf_fonts.cache_clear()
    monkeypatch.setattr(Path, "is_file", lambda self: False)
    with pytest.raises(rep.ReportError, match="шрифт"):
        rep.pdf_fonts()
    monkeypatch.undo()
    rep.pdf_fonts.cache_clear()
    assert rep.pdf_fonts() == ("Report", "Report-Bold")
