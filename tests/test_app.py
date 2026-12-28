"""Приложение целиком: открывается без ошибок, и числа на экране совпадают с results.csv."""
import pandas as pd
from streamlit.testing.v1 import AppTest


def test_screen_matches_results():
    saved = pd.read_csv("results.csv").risk_score
    alerts, middle = int((saved >= 70).sum()), int(saved.between(40, 69).sum())
    app = AppTest.from_file("../app.py", default_timeout=120).run()
    assert not app.exception
    assert [m.value for m in app.metric][:4] == ["1000", "205", "52 570 190", str(alerts)]
    assert app.radio(key="tx_view").options == [f"Подозрительные ({alerts})", f"Средний риск ({middle})", "Все операции (1000)"]
