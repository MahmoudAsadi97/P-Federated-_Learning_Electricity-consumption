"""A second Brussels calendar, made with the standard library only (no pandas, no netload code)."""
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo


def count_labels():
    """Walk through 2024 in real time (UTC) and count each local (date, quarter-hour) label."""
    brussels = ZoneInfo("Europe/Brussels")
    moment = datetime(2024, 1, 1, tzinfo=brussels).astimezone(timezone.utc)
    end = datetime(2025, 1, 1, tzinfo=brussels).astimezone(timezone.utc)
    labels = Counter()
    while moment < end:
        local = moment.astimezone(brussels)
        labels[local.date(), local.hour * 4 + local.minute // 15] += 1
        moment += timedelta(minutes=15)
    return labels


def readings_per_day():
    """Return {date: number of readings}."""
    per_day = Counter()
    for (day, _), count in count_labels().items():
        per_day[day] += count
    return per_day


SPRING, AUTUMN = date(2024, 3, 31), date(2024, 10, 27)
