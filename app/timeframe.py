import calendar
import re
from datetime import datetime, timezone


MONTHS = {
    name.lower(): number
    for number, name in enumerate(calendar.month_name)
    if name
}

MONTH_PATTERN = "|".join(
    month.capitalize()
    for month in MONTHS
)


def _month_bounds(year, month):
    last_day = calendar.monthrange(year, month)[1]

    return (
        datetime(
            year,
            month,
            1,
            0,
            0,
            0,
            tzinfo=timezone.utc,
        ),
        datetime(
            year,
            month,
            last_day,
            23,
            59,
            59,
            999999,
            tzinfo=timezone.utc,
        ),
    )


def _year_bounds(year):
    return (
        datetime(
            year,
            1,
            1,
            0,
            0,
            0,
            tzinfo=timezone.utc,
        ),
        datetime(
            year,
            12,
            31,
            23,
            59,
            59,
            999999,
            tzinfo=timezone.utc,
        ),
    )


def parse_timeframe(text, reference_time=None):
    if not isinstance(text, str):
        raise TypeError("text must be a string.")

    text = " ".join(text.strip().split())

    if not text:
        return None

    if reference_time is None:
        reference_time = datetime.now(timezone.utc)
    elif not isinstance(reference_time, datetime):
        raise TypeError("reference_time must be a datetime or None.")
    elif reference_time.tzinfo is None:
        reference_time = reference_time.replace(
            tzinfo=timezone.utc,
        )
    else:
        reference_time = reference_time.astimezone(
            timezone.utc,
        )

    relative_match = re.search(
        r"\b(last|this)\s+(month|year)\b",
        text,
        re.IGNORECASE,
    )

    if relative_match:
        direction = relative_match.group(1).lower()
        unit = relative_match.group(2).lower()

        if unit == "month":
            year = reference_time.year
            month = reference_time.month

            if direction == "last":
                month -= 1

                if month == 0:
                    month = 12
                    year -= 1

            start_time, end_time = _month_bounds(
                year,
                month,
            )

            if direction == "this":
                end_time = reference_time
        else:
            year = reference_time.year

            if direction == "last":
                year -= 1

            start_time, end_time = _year_bounds(year)

            if direction == "this":
                end_time = reference_time

        return {
            "kind": f"{direction}_{unit}",
            "start_time": start_time,
            "end_time": end_time,
            "matched_text": relative_match.group(0),
        }

    month_range = re.search(
        rf"\b(?:between\s+)?"
        rf"({MONTH_PATTERN})\s+"
        rf"(?:through|to|and)\s+"
        rf"({MONTH_PATTERN})\s+"
        rf"(\d{{4}})\b",
        text,
        re.IGNORECASE,
    )

    if month_range:
        start_month = MONTHS[
            month_range.group(1).lower()
        ]
        end_month = MONTHS[
            month_range.group(2).lower()
        ]
        year = int(month_range.group(3))

        if start_month > end_month:
            raise ValueError(
                "Month range must run forward within one year."
            )

        start_time, _ = _month_bounds(
            year,
            start_month,
        )
        _, end_time = _month_bounds(
            year,
            end_month,
        )

        return {
            "kind": "month_range",
            "start_time": start_time,
            "end_time": end_time,
            "matched_text": month_range.group(0),
        }

    single_month = re.search(
        rf"\b({MONTH_PATTERN})\s+(\d{{4}})\b",
        text,
        re.IGNORECASE,
    )

    if single_month:
        month = MONTHS[
            single_month.group(1).lower()
        ]
        year = int(single_month.group(2))
        start_time, end_time = _month_bounds(
            year,
            month,
        )

        return {
            "kind": "month",
            "start_time": start_time,
            "end_time": end_time,
            "matched_text": single_month.group(0),
        }

    year_match = re.search(
        r"\b(?:in\s+|during\s+)?(\d{4})\b",
        text,
        re.IGNORECASE,
    )

    if year_match:
        year = int(year_match.group(1))
        start_time, end_time = _year_bounds(year)

        return {
            "kind": "year",
            "start_time": start_time,
            "end_time": end_time,
            "matched_text": year_match.group(0),
        }

    return None
