"""Экспорт плана поездки в iCalendar."""
from __future__ import annotations

from datetime import UTC, date, datetime
from typing import Any


def _esc(text: str) -> str:
    return text.replace("\\", "\\\\").replace(";", "\\;").replace(",", "\\,").replace("\n", "\\n")


def _fold(line: str) -> str:
    out, current = [], b""
    for ch in line:
        encoded = ch.encode()
        if len(current) + len(encoded) > 73:
            out.append(current.decode())
            current = b" "
        current += encoded
    out.append(current.decode())
    return "\r\n".join(out)


def _local(value: str) -> str:
    return datetime.strptime(value, "%d.%m.%Y %H:%M").strftime("%Y%m%dT%H%M%S")


def _day(value: str) -> str:
    return date.fromisoformat(value).strftime("%Y%m%d")


def trip_ics(trip: dict[str, Any]) -> str:
    plan = trip["plan"]
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    lines = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//travel_agent//RU", "CALSCALE:GREGORIAN"]

    def event(kind: str, summary: str, start: str, end: str, location: str) -> None:
        lines.extend([
            "BEGIN:VEVENT", f"UID:trip-{trip['id']}-{kind}@travel-agent", f"DTSTAMP:{stamp}", start, end,
            f"SUMMARY:{_esc(summary)}", f"LOCATION:{_esc(location)}",
            "DESCRIPTION:План поездки. Это не бронирование.", "END:VEVENT",
        ])

    if plan["type"] == "package":
        event("package", plan["package"]["title"], f"DTSTART;VALUE=DATE:{_day(plan['date_from'])}",
              f"DTEND;VALUE=DATE:{_day(plan['date_to'])}", plan["destination"])
    else:
        for kind, label in (("outbound", "Туда"), ("return", "Обратно")):
            t = plan[kind]
            # Время местное для каждого города, поэтому событие начинается в момент отправления.
            event(kind, f"{label}: {t['carrier']} {t['number']}", f"DTSTART:{_local(t['depart_at'])}",
                  f"DURATION:PT{_minutes(t['duration'])}M", f"{t['origin']} → {t['destination']}")
        hotel = plan["hotel"]
        event("hotel", hotel["name"], f"DTSTART;VALUE=DATE:{_day(hotel.get('check_in') or plan['date_from'])}",
              f"DTEND;VALUE=DATE:{_day(plan['date_to'])}", hotel["city"])
    lines.append("END:VCALENDAR")
    return "\r\n".join(_fold(line) for line in lines) + "\r\n"


def _minutes(duration: str) -> int:
    hours, _, minutes, _ = duration.split()
    return int(hours) * 60 + int(minutes)
