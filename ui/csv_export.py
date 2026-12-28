import csv
import io


def to_csv(header, rows):
    """CSV для русского Excel: точка с запятой, UTF-8 с меткой. Текст, похожий на формулу, остаётся текстом."""
    safe = lambda v: "'" + v if isinstance(v, str) and v[:1] in ("=", "+", "-", "@", "\t", "\r") else v
    out = io.StringIO()
    table = csv.writer(out, delimiter=";")
    table.writerow(header)
    table.writerows([safe(v) for v in row] for row in rows)
    return out.getvalue().encode("utf-8-sig")
