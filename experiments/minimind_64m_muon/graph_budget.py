"""Additional read-only UTC budget check for the long graph confirmation."""
from datetime import datetime, timedelta, timezone
from decimal import Decimal


def money(value, signed=False):
    if type(value) not in (int, float):
        raise ValueError
    result = Decimal(str(value))
    if not result.is_finite() or (not signed and result < 0):
        raise ValueError
    return result


def midnight(value):
    date = datetime.fromisoformat(value)
    if date.utcoffset() is None:
        raise ValueError
    utc = date.astimezone(timezone.utc)
    if utc.time() != datetime.min.time():
        raise ValueError
    return utc


def verify_headroom(api, reserve, minutes):
    """Keep the provider gate. Independently require sufficient REST headroom for the entire lease."""
    def read(path):
        reply = api.call(path)
        if not isinstance(reply, dict) or any(reply.get(k) for k in ("error", "errors", "pagination")):
            raise ValueError
        return reply

    try:
        today = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
        first, end = today.replace(day=1), today + timedelta(days=1)
        balance = money(read("/billing/balance")["balanceAmount"])
        hourly = money(read("/account/limits")["spendRate"]["current"])
        report = read(f"/billing?bucketSize=day&lastN={today.day}")
        meta, rows = report["metadata"], report["records"]
        query = meta["query"]
        if (query["bucketSize"] != "day" or midnight(query["startTime"]) != first
                or midnight(query["endTime"]) != end or not isinstance(rows, list)
                or type(meta["recordCount"]) is not int or meta["recordCount"] != len(rows)):
            raise ValueError
        days = {}
        for row in rows:
            day = midnight(row["startTime"])
            if day in days or not first <= day < end or midnight(row["endTime"]) != day + timedelta(days=1):
                raise ValueError
            days[day] = money(row["totalAmount"], signed=True)
        total = money(meta["totals"]["totalAmount"], signed=True)
        if ((not days and total != 0) or abs(sum(days.values()) - total) > Decimal("1e-9")
                or datetime.now(timezone.utc).date() != today.date()):
            raise ValueError
        charged = max(abs(total), sum(map(abs, days.values()), Decimal(0)))
        allowance = money(reserve)
        if balance < allowance or (charged + allowance) * 60 + hourly * max(minutes, 60) > 500 * 60:
            raise ValueError
    except (ValueError, ArithmeticError, KeyError, TypeError, RuntimeError):
        raise RuntimeError("Unable to verify REST monthly budget and full-duration headroom") from None
    return dict(rest_headroom_sufficient=True, projection_minutes=max(minutes, 60))
