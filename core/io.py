import io
import pandas as pd

COLUMNS = ["transaction_id", "timestamp", "sender_account", "receiver_account",
           "amount", "channel", "city", "sender_account_age_days"]

def read_table(source):
    """Читает CSV: UTF-8 или Windows-1251, разделитель запятая или точка с запятой."""
    try:
        raw = source.getvalue() if hasattr(source, "getvalue") else open(source, "rb").read()
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = raw.decode("cp1251")
        head = text.split("\n", 1)[0]
        return pd.read_csv(io.StringIO(text), sep=";" if head.count(";") > head.count(",") else ",")
    except Exception as e:
        raise ValueError(f"Не удалось прочитать CSV: {e}")

def load_csv(source):
    """Читает путь или загруженный файл. Любая проблема -> ValueError с понятным текстом."""
    df = read_table(source)
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError("Нет колонок: " + ", ".join(missing))
    if df.empty:
        raise ValueError("В файле нет строк.")
    df = df[COLUMNS].copy()
    if df.isna().any().any():
        raise ValueError("Есть пустые значения.")
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    for c in ["amount", "sender_account_age_days"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    if df.replace([float("inf"), float("-inf")], float("nan")).isna().any().any():
        raise ValueError("Неверный формат даты или числа.")
    if (df["amount"] <= 0).any() or (df["sender_account_age_days"] < 0).any():
        raise ValueError("Сумма должна быть > 0, возраст счёта >= 0.")
    for c in ["transaction_id", "sender_account", "receiver_account", "city", "channel"]:
        df[c] = df[c].astype(str)
    if df["transaction_id"].duplicated().any():
        raise ValueError("Повторяющиеся transaction_id.")
    return df.sort_values(["timestamp", "transaction_id"]).reset_index(drop=True)
