import datetime
from collections.abc import Callable
from zoneinfo import ZoneInfo


def make_current_time(
    zone_info: ZoneInfo,
    get_now: Callable[[], datetime.datetime] | None = None,
) -> Callable[[], str]:

    if get_now is None:
        get_now = lambda: datetime.datetime.now(datetime.UTC)

    def current_time() -> str:
        """Return the current date, time, weekday, and time zone.
        Use it for any question about the time or the date, and before you work
        out a relative date such as "tomorrow" or "next Tuesday".
        """
        now = get_now().astimezone(zone_info)

        return f"{now.strftime('%A %Y-%m-%d %H:%M')} ({now.tzinfo!s} {now.strftime('UTC%:z')})"

    return current_time
