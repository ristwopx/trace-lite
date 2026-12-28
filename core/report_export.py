"""Отчёт по одному счёту (бонус): PDF с графом и CSV с операциями.

Модуль только читает готовые оценки и возвращает байты. Файл results.csv он не открывает и не меняет.
Зависимости: reportlab (PDF) и matplotlib (картинка графа, а ещё шрифт DejaVu Sans с кириллицей и знаком ₸).
"""
from __future__ import annotations

import csv
import io
import re
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping
from xml.sax.saxutils import escape

import networkx as nx
import pandas as pd

from .ai_assistant import DISCLAIMER, Brief
from .config import HIGH, MID
from .explain import money, plural
from .graph import account_view

MAX_PDF_ROWS = 25
ETHICS = ("Риск-скор не доказывает нарушение и не основание ограничивать человека или его счёт. Он показывает, что проверить первым. "
          "Система может ошибаться: например, крупная покупка машины выглядит необычно, но это не повод для подозрений.")
HIGH_COLOR, MID_COLOR, LOW_COLOR = "#c4311f", "#a86400", "#5f7285"
TX_COLUMNS = ["transaction_id", "timestamp", "direction", "counterparty", "amount", "channel", "city", "risk_score"]


class ReportError(Exception):
    """Отчёт собрать нельзя. Текст можно показать пользователю."""


def risk_color(score: float) -> str:
    return HIGH_COLOR if score >= HIGH else MID_COLOR if score >= MID else LOW_COLOR


def report_name(account_id: str, extension: str) -> str:
    """report_ACC0042.pdf. Лишние символы из чужого файла в имя не попадут."""
    return f"report_{re.sub(r'[^0-9A-Za-zА-Яа-яЁё_-]+', '_', account_id)[:60] or 'account'}.{extension}"


def account_transactions(account_id: str, df_tx: pd.DataFrame) -> pd.DataFrame:
    """Все операции счёта с направлением и вторым счётом, сначала самые рискованные и крупные."""
    rows = df_tx[(df_tx.sender_account == account_id) | (df_tx.receiver_account == account_id)]
    sent = rows.sender_account == account_id
    rows = rows.assign(direction=sent.map({True: "исходящая", False: "входящая"}),
                       counterparty=rows.receiver_account.where(sent, rows.sender_account))
    return rows.sort_values(["risk_score", "amount", "transaction_id"], ascending=[False, False, True])[TX_COLUMNS].reset_index(drop=True)


# ---------- картинка графа ----------

def render_account_graph_png(G: nx.MultiDiGraph, account_id: str, risk_map: Mapping[str, int], hops: int = 2,
                             out_path: str | Path | None = None) -> bytes | None:
    """PNG с теми же счетами, что на экране «Связи счёта». None, если рисовать нечего или нет matplotlib.

    Рисуем без браузера и без pyplot, поэтому работает и в Streamlit Community Cloud.
    """
    try:
        from matplotlib.figure import Figure
        from matplotlib.patches import FancyBboxPatch, PathPatch, Polygon
        from matplotlib.path import Path as Curve
    except ImportError:
        return None
    if account_id not in G or not (G.in_degree(account_id) or G.out_degree(account_id)):
        return None
    rows = [{"sender_account": a, "receiver_account": b, "transaction_id": d["transaction_id"], "timestamp": d["timestamp"],
             "amount": d["amount"], "risk_score": d["risk_score"], "reasons": ""} for a, b, d in G.edges(data=True)]
    accounts = pd.DataFrame({"account": list(G), "risk_score": [int(risk_map.get(a, 0)) for a in G], "reasons": ""})
    view = account_view(pd.DataFrame(rows), accounts, account_id, hops)
    if not view["edges"]:
        return None

    columns: dict[int, list[dict[str, Any]]] = {}
    for item in view["nodes"] + view["more"]:
        columns.setdefault(item["col"], []).append(item)
    order = sorted(columns)
    width, w, h, step = 7.2, 0.86, 0.27, 0.4                         # дюймы: картинка ложится в страницу без масштабирования
    gap = min((width - 0.1 - w) / max(1, len(order) - 1), 2.4)
    far = any(abs(_col(view, e["a"]) - _col(view, e["b"])) > 1 for e in view["edges"])
    top = 0.38 if far else 0.12                                      # место для дуг, которые обходят середину
    height = top + 0.12 + max(len(c) for c in columns.values()) * step
    fig = Figure(figsize=(width, height), dpi=200, facecolor="white")
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.axis("off")
    left, at = (width - gap * (len(order) - 1)) / 2, {}
    for i, c in enumerate(order):
        for j, item in enumerate(columns[c]):
            x, y = left + i * gap, top + (height - top - 0.12) / 2 + (j - (len(columns[c]) - 1) / 2) * step
            if "id" in item:
                at[item["id"]] = (x, y)
            else:
                ax.text(x, y, item["text"], ha="center", va="center", fontsize=6.5, color="#69707d")

    largest = max(e["amount"] for e in view["edges"])
    arcs = 0
    for e in sorted(view["edges"], key=lambda e: e["score"]):
        (x1, y1), (x2, y2) = at[e["a"]], at[e["b"]]
        side, color = (1 if x2 >= x1 else -1), risk_color(e["score"])
        if x1 == x2:                                                 # счета в одной колонке: обходим сбоку
            out = x1 + w / 2 + 0.28
            p = [(x1 + w / 2, y1), (out, y1), (out, y2), (x2 + w / 2 + 0.03, y2)]
        elif abs(_col(view, e["a"]) - _col(view, e["b"])) > 1:       # через колонку: дугой сверху
            peak = 0.1 + 0.07 * (arcs % 3)
            arcs += 1
            p = [(x1, y1 - h / 2), (x1, (8 * peak - y1 - y2) / 6), (x2, (8 * peak - y1 - y2) / 6), (x2, y2 - h / 2 - 0.03)]
        else:
            shift = 0.05 * side if any(o["a"] == e["b"] and o["b"] == e["a"] for o in view["edges"]) else 0
            a, b = (x1 + side * w / 2, y1 + shift), (x2 - side * (w / 2 + 0.03), y2 + shift)
            p = [a, ((a[0] + b[0]) / 2, a[1]), ((a[0] + b[0]) / 2, b[1]), b]
        line = 0.6 + 1.8 * (e["amount"] / largest) ** 0.5
        ax.add_patch(PathPatch(Curve(p, [Curve.MOVETO] + [Curve.CURVE4] * 3), fill=False, edgecolor=color, linewidth=line,
                               alpha=1 if e["score"] >= MID else 0.55, zorder=1 + (e["score"] >= MID)))
        near, end = _bezier(p, 0.93), p[3]
        size = ((end[0] - near[0]) ** 2 + (end[1] - near[1]) ** 2) ** 0.5 or 1
        ux, uy = (end[0] - near[0]) / size * 0.075, (end[1] - near[1]) / size * 0.075
        ax.add_patch(Polygon([end, (end[0] - ux - uy * 0.5, end[1] - uy + ux * 0.5), (end[0] - ux + uy * 0.5, end[1] - uy - ux * 0.5)],
                             closed=True, facecolor=color, edgecolor="none", zorder=3))
        if not e["quiet"] and x1 != x2:
            ins, outs = sum(o["b"] == e["b"] for o in view["edges"]), sum(o["a"] == e["a"] for o in view["edges"])
            x, y = _bezier(p, 0.5 if ins == outs or abs(x2 - x1) > gap * 1.5 else 0.3 if ins > outs else 0.7)      # ближе к концу, где стрелки расходятся
            ax.text(x, y, e["amountText"], ha="center", va="center", fontsize=6, zorder=4,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8})
    for n in view["nodes"]:
        x, y = at[n["id"]]
        color, focus = risk_color(n["score"]), n["id"] == account_id
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.05", facecolor="white",
                                    edgecolor=color, linewidth=2 if focus else 0.9, zorder=5))
        ax.add_patch(FancyBboxPatch((x + w / 2 - 0.28, y - 0.08), 0.24, 0.16, boxstyle="round,pad=0,rounding_size=0.03",
                                    facecolor=color, edgecolor="none", zorder=6))
        name = n["id"] if len(n["id"]) <= 8 else n["id"][:7] + "…"
        ax.text(x - w / 2 + 0.05, y, name, ha="left", va="center", fontsize=6.8, fontweight="bold" if focus else "normal", zorder=7, parse_math=False)
        ax.text(x + w / 2 - 0.16, y, str(n["score"]), ha="center", va="center", fontsize=6.5, color="white", fontweight="bold", zorder=7)
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png")
    if out_path:
        Path(out_path).write_bytes(buffer.getvalue())
    return buffer.getvalue()


def _col(view: Mapping[str, Any], account: str) -> int:
    return next(n["col"] for n in view["nodes"] if n["id"] == account)


def _bezier(p: list[tuple[float, float]], t: float) -> tuple[float, float]:
    k = ((1 - t) ** 3, 3 * (1 - t) ** 2 * t, 3 * (1 - t) * t * t, t ** 3)
    return sum(a * q[0] for a, q in zip(k, p)), sum(a * q[1] for a, q in zip(k, p))


# ---------- CSV ----------

def summary_rows(account_id: str, s: Mapping[str, Any]) -> list[tuple[str, str]]:
    """Показатели счёта для обоих форматов. s: контекст из ai_assistant.build_account_context."""
    flow = lambda f: f"{plural(f['transfers'], 'перевод', 'перевода', 'переводов')} на {money(f['sum'])}" if f["transfers"] else "нет"
    age = s["account_age_days"]
    schemes = "; ".join(f"{x['title']} ({x['role']})" for x in s["graph"]["schemes"]) or "нет"
    return [("Счёт", account_id), ("Риск-скор", str(s["risk_score"])), ("Уровень риска", s["risk_level"]),
            ("Входящие", flow(s["incoming"])), ("Исходящие", flow(s["outgoing"])),
            ("Возраст счёта", plural(age, "день", "дня", "дней") if age is not None else "нет данных: счёт ничего не отправлял"),
            ("Соседей на 1 шаг / на 2 шага", f"{s['graph']['neighbours_1_step']} / {s['graph']['neighbours_2_steps']}"),
            ("Схемы", schemes)]


def build_account_csv_report(account_id: str, df_account_tx: pd.DataFrame, account_summary: Mapping[str, Any]) -> bytes:
    """Сначала показатели счёта, после пустой строки таблица всех операций. UTF-8 с BOM, разделитель запятая."""
    safe = lambda v: "'" + v if isinstance(v, str) and v[:1] in ("=", "+", "-", "@", "\t", "\r") else v      # Excel не примет текст за формулу
    out = io.StringIO()
    table = csv.writer(out, lineterminator="\r\n")
    table.writerow(["Показатель", "Значение"])
    for name, value in summary_rows(account_id, account_summary):
        table.writerow([name, safe(value.replace("\u00a0", " "))])
    for i, reason in enumerate(account_summary["reasons"], 1):
        table.writerow([f"Причина {i}", safe(reason.replace("\u00a0", " "))])
    table.writerow(["Важно", DISCLAIMER])
    table.writerow([])
    table.writerow(TX_COLUMNS)
    for r in df_account_tx.to_dict("records"):
        table.writerow([safe(f"{r[c]:%Y-%m-%d %H:%M:%S}" if c == "timestamp" else r[c]) for c in TX_COLUMNS])
    return out.getvalue().encode("utf-8-sig")


# ---------- PDF ----------

@lru_cache(maxsize=1)
def pdf_fonts() -> tuple[str, str]:
    """Обычный и жирный шрифт с кириллицей. Ищем в matplotlib, затем в системе, проверяя, что файл существует."""
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFError, TTFont
    folders = [Path("/usr/share/fonts/truetype/dejavu"), Path("/usr/share/fonts/dejavu"), Path("/Library/Fonts"),
               Path("/System/Library/Fonts/Supplemental"), Path("C:/Windows/Fonts")]
    try:
        import matplotlib
        folders.insert(0, Path(matplotlib.get_data_path()) / "fonts" / "ttf")
    except ImportError:
        pass
    for folder in folders:
        for regular, bold in (("DejaVuSans.ttf", "DejaVuSans-Bold.ttf"), ("Arial.ttf", "Arial Bold.ttf"), ("arial.ttf", "arialbd.ttf")):
            if (folder / regular).is_file() and (folder / bold).is_file():
                try:
                    pdfmetrics.registerFont(TTFont("Report", str(folder / regular)))
                    pdfmetrics.registerFont(TTFont("Report-Bold", str(folder / bold)))
                    pdfmetrics.registerFontFamily("Report", normal="Report", bold="Report-Bold", italic="Report", boldItalic="Report-Bold")
                    return "Report", "Report-Bold"
                except (TTFError, OSError):
                    continue
    raise ReportError("Не найден шрифт с кириллицей. Установите matplotlib (pip install -r requirements.txt) или скачайте CSV.")


def build_account_pdf_report(account_id: str, account_summary: Mapping[str, Any], df_account_tx: pd.DataFrame,
                             graph_png_bytes: bytes | None, ai_draft: Brief | None = None) -> bytes:
    """PDF на 1-3 страницы. Без картинки графа, операций или справки отчёт всё равно собирается."""
    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import ParagraphStyle
        from reportlab.lib.units import mm
        from reportlab.lib.utils import ImageReader
        from reportlab.pdfgen.canvas import Canvas
        from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    except ImportError:
        raise ReportError("Для PDF нужна библиотека reportlab: pip install -r requirements.txt. CSV работает и без неё.") from None
    font, bold = pdf_fonts()
    s, width = account_summary, A4[0] - 28 * mm - 12      # поля страницы и внутренний отступ рамки reportlab
    ink, mute, line, color = colors.HexColor("#262730"), colors.HexColor("#5b6270"), colors.HexColor("#d5d9e0"), colors.HexColor(risk_color(s["risk_score"]))
    style = lambda size=9, name=font, **k: ParagraphStyle(name + str(size), fontName=name, fontSize=size, leading=size * 1.38, textColor=k.pop("textColor", ink), **k)
    text, small, head = style(), style(7.5, textColor=mute), style(11, bold, spaceBefore=9, spaceAfter=4)
    para = lambda value, st=text: Paragraph(escape(str(value)), st)
    points = lambda items: [Paragraph(f"•&nbsp;&nbsp;{i}", ParagraphStyle("point", parent=text, leftIndent=11, firstLineIndent=-11, spaceAfter=2)) for i in items]

    score = Table([[Paragraph(f"<font name='{bold}' size='24' color='white'>{s['risk_score']}</font>", style(24, alignment=1)),
                    [para(f"Счёт {account_id}", style(15, bold)), Spacer(1, 3),
                     Paragraph(f"Риск <b>{s['risk_score']} из 100</b>, уровень: <b>{escape(s['risk_level'])}</b>. Порог тревоги: {HIGH}.", text)]]],
                  colWidths=[24 * mm, width - 24 * mm], rowHeights=[17 * mm])
    score.setStyle(TableStyle([("BACKGROUND", (0, 0), (0, 0), color), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("BOX", (0, 0), (-1, -1), 0.8, color),
                               ("LEFTPADDING", (1, 0), (1, 0), 10)]))
    note = Table([[Paragraph(f"<b>{escape(DISCLAIMER)}</b>", text)]], colWidths=[width])
    note.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fdf1e3")), ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    story: list[Any] = [para(f"TRACE Lite · отчёт по счёту · {datetime.now():%d.%m.%Y %H:%M}", small), Spacer(1, 4), score, Spacer(1, 5), note]

    story += [para("Причины оценки", head), *points(escape(r) for r in s["reasons"])]
    facts = Table([[para(n, small), para(v)] for n, v in summary_rows(account_id, s)[3:]], colWidths=[48 * mm, width - 48 * mm])
    facts.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -2), 0.4, line), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (0, -1), 0),
                               ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
    story += [para("Показатели", head), facts]

    title, picture = para("Граф связей: откуда пришли деньги и куда ушли", head), None
    if graph_png_bytes:
        try:
            w, h = ImageReader(io.BytesIO(graph_png_bytes)).getSize()
            scale = min(width / w, 120 * mm / h)
            picture = Image(io.BytesIO(graph_png_bytes), w * scale, h * scale)
        except Exception:      # битая картинка не должна срывать отчёт
            picture = None
    if picture:
        legend = " &nbsp; ".join(f"<font color='{c}'>■</font> риск {t}" for c, t in ((HIGH_COLOR, "70–100"), (MID_COLOR, "40–69"), (LOW_COLOR, "0–39")))
        story.append(KeepTogether([title, picture, Paragraph(f"{legend} &nbsp; Слева отправители, справа получатели, до 2 шагов. Показаны главные связи.", small)]))
    else:
        story += [title, para("Картинку графа построить не удалось: у счёта нет переводов с другими счетами или недоступна библиотека рисования.", text)]

    total, rows = len(df_account_tx), df_account_tx.head(MAX_PDF_ROWS)
    story.append(para("Ключевые операции", head))
    if total:
        cell, num = style(7.5), style(7.5, alignment=2)
        data = [[Paragraph(f"<b>{t}</b>", num if t in ("Сумма", "Риск") else cell) for t in ("Операция", "Время", "Направление", "Второй счёт", "Сумма", "Канал", "Город", "Риск")]]
        looks = [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f1f3f6")), ("LINEBELOW", (0, 0), (-1, -1), 0.4, line), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                 ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4), ("TOPPADDING", (0, 0), (-1, -1), 1.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5)]
        for r in rows.to_dict("records"):
            data.append([para(r["transaction_id"], cell), para(f"{r['timestamp']:%d.%m.%Y %H:%M}", cell), para(r["direction"], cell), para(r["counterparty"], cell),
                         para(money(r["amount"]), num), para(r["channel"], cell), para(r["city"], cell),
                         Paragraph(f"<font color='{risk_color(r['risk_score'])}'><b>{int(r['risk_score'])}</b></font>", num)])
        widths = [19, 30, 27, 23, 25, 16, 26, 13]
        table = Table(data, colWidths=[x * width / sum(widths) for x in widths], repeatRows=1)
        table.setStyle(TableStyle(looks))
        story.append(table)
        if total > len(rows):
            story += [Spacer(1, 3), para(f"Показаны {len(rows)} операций из {total}: самые рискованные и крупные. Полный список в CSV-отчёте.", small)]
    else:
        story.append(para("Операций по счёту нет."))

    if ai_draft:
        source = f"Текст подготовил ИИ ({ai_draft.model}), номера операций и суммы сверены с данными." if ai_draft.source == "llm" else "Собрано по шаблону без ИИ."
        ids = lambda t: f" <font size='7.5' color='#5b6270'>[{escape(', '.join(t.transaction_ids))}]</font>" if t.transaction_ids else ""
        first, *rest = points(escape(t.text) + ids(t) for t in ai_draft.theses)
        story += [KeepTogether([para("Черновик справки", head), para(source, small), Spacer(1, 3), first]), *rest]
        for name, items in (("Возможные обычные причины", ai_draft.ordinary), ("Что проверить", ai_draft.checks), ("Чего не хватает", ai_draft.missing)):
            if items:
                story.append(KeepTogether([Spacer(1, 3), Paragraph(f"<b>{name}</b>", text), *points(map(escape, items))]))
    story += [Spacer(1, 7), KeepTogether([para(ETHICS, small)])]

    class Numbered(Canvas):
        """Номер страницы «1 из 3» известен только в конце, поэтому страницы дописываем перед сохранением."""
        def __init__(self, *a: Any, **k: Any) -> None:
            super().__init__(*a, **k)
            self.pages: list[dict[str, Any]] = []

        def showPage(self) -> None:
            self.pages.append(dict(self.__dict__))
            self._startPage()

        def save(self) -> None:
            for page in self.pages:
                self.__dict__.update(page)
                self.setFont(font, 7)
                self.setFillColor(mute)
                self.drawString(14 * mm, 8 * mm, DISCLAIMER)
                self.drawRightString(A4[0] - 14 * mm, 8 * mm, f"{account_id[:40]} · стр. {self._pageNumber} из {len(self.pages)}")
                super().showPage()
            super().save()

    buffer = io.BytesIO()
    SimpleDocTemplate(buffer, pagesize=A4, leftMargin=14 * mm, rightMargin=14 * mm, topMargin=12 * mm, bottomMargin=15 * mm,
                      title=f"Отчёт по счёту {account_id}", author="TRACE Lite").build(story, canvasmaker=Numbered)
    return buffer.getvalue()
