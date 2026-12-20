import datetime
from zoneinfo import ZoneInfo

import pytest

from alfred.tools.clock import make_current_time


class TestClockTool:
    @pytest.mark.parametrize(
        ("timezone", "utc_now", "expected"),
        [
            pytest.param(
                "Europe/Paris",
                "2026-12-17T13:40:00Z",
                "Thursday 2026-12-17 14:40 (Europe/Paris UTC+01:00)",
                id="paris-winter",
            ),
            pytest.param(
                "Europe/Paris",
                "2026-07-14T10:00:00Z",
                "Tuesday 2026-07-14 12:00 (Europe/Paris UTC+02:00)",
                id="paris-summer",
            ),
            pytest.param(
                "America/New_York",
                "2026-12-17T13:40:00Z",
                "Thursday 2026-12-17 08:40 (America/New_York UTC-05:00)",
                id="new-york-negative-offset",
            ),
            pytest.param(
                "Europe/Paris",
                "2026-12-17T23:30:00Z",
                "Friday 2026-12-18 00:30 (Europe/Paris UTC+01:00)",
                id="paris-after-midnight",
            ),
        ],
    )
    def test_returns_local_time_in_configured_zone(self, timezone, utc_now, expected):
        fixed_now = datetime.datetime.fromisoformat(utc_now)
        tool = make_current_time(
            zone_info=ZoneInfo(timezone), get_now=lambda: fixed_now
        )
        result = tool()
        assert result == expected
