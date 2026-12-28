"""Объясняет нулевой риск фактами из данных: что проверено и почему тревоги нет."""
from collections import defaultdict
from datetime import timedelta
from statistics import median
from .config import MID

HOUR = timedelta(hours=1)


def money(x):
    return f"{x:,.0f}".replace(",", "\u00a0") + "\u00a0₸"


def plural(n, one, few, many):
    word = many if 11 <= n % 100 <= 14 else one if n % 10 == 1 else few if 2 <= n % 10 <= 4 else many
    return f"{n} {word}"


def times(x):
    return f"в {x:.0f} раз" + ("а" if 2 <= round(x) % 10 <= 4 and not 12 <= round(x) % 100 <= 14 else "")


def passed_on(e, out):
    """Получатель отправил дальше хотя бы половину суммы в течение часа."""
    return any(timedelta(0) <= f["timestamp"] - e["timestamp"] <= HOUR and f["amount"] >= e["amount"] / 2
               for f in out.get(e["receiver_account"], []) if f["transaction_id"] != e["transaction_id"])


def calm_transaction(r, out):
    others = [x["amount"] for x in out[r["sender_account"]] if x["transaction_id"] != r["transaction_id"]]
    why = []
    if others:
        usual = median(others)
        if r["amount"] >= 5 * usual:
            why.append(f"Сумма {times(r['amount'] / usual)} выше обычной для счёта, но другие признаки риска не сработали")
        elif r["amount"] >= 2 * usual:
            why.append(f"Сумма выше обычной для счёта ({money(usual)}), но не резко")
        else:
            why.append(f"Сумма не выше обычной для счёта ({money(usual)})")
    else:
        why.append("Единственный перевод счёта, сравнить сумму не с чем")
    if not passed_on(r, out):
        why.append("Получатель не переслал деньги дальше в течение часа")
    if r["timestamp"].hour < 6:
        why.append(f"Ночное время ({r['timestamp']:%H:%M}), но это не серия переводов")
    return "; ".join(why)


def calm_account(a, out, inc, scores):
    sent, got = out.get(a, []), inc.get(a, [])
    why = []
    # Счёт рядом с подозрительной операцией: это главное, что нужно знать аналитику.
    near = []
    for items, verb in ((got, "получил"), (sent, "отправил")):
        risky = [r for r in items if scores[r["transaction_id"]] >= MID]
        if risky:
            ids = ", ".join(r["transaction_id"] for r in risky[:2]) + (" и др." if len(risky) > 2 else "")
            top = max(scores[r["transaction_id"]] for r in risky)
            what = "перевод" if len(risky) == 1 else plural(len(risky), "перевод", "перевода", "переводов")
            near.append(f"{verb} {what} с риском {'' if len(risky) == 1 else 'до '}{top} ({ids})")
    if near:
        text = " и ".join(near)
        why.append(text[0].upper() + text[1:] + ", но у самого счёта признаков схемы нет")
    if not sent:
        people = len({r["sender_account"] for r in got})
        why.append(f"Только получает деньги: {plural(len(got), 'перевод', 'перевода', 'переводов')} "
                   f"от {plural(people, 'счёта', 'счетов', 'счетов')}, дальше ничего не отправлял")
    else:
        amounts = [r["amount"] for r in sent]
        usual, top = median(amounts), max(amounts)
        if len(sent) < 3:
            why.append(f"Мало операций: {plural(len(sent), 'исходящий перевод', 'исходящих перевода', 'исходящих переводов')}, "
                       f"не больше {money(top)}")
        elif top >= 5 * usual:
            why.append(f"Есть перевод {money(top)}, {times(top / usual)} выше обычного, но другие признаки риска не сработали")
        else:
            why.append(f"Суммы без резких скачков: обычно {money(usual)}, максимум {money(top)}")
        if got and not any(passed_on(r, out) for r in got):
            why.append("Не пересылал полученные деньги дальше в течение часа")
        elif len(sent) >= 5:
            why.append("Нет серий из 5 и более переводов за час")
    return "; ".join(why[:3])
