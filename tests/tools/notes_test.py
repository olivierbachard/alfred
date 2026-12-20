import datetime
import re
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from alfred.agent.tools import ToolError, ToolRegistrationError
from alfred.tools.notes import (
    MAX_CHARS_READ,
    NEW_NOTE_LINE_PATTERN,
    make_notes_tools,
)

NOTES_25_FIXTURE = Path(__file__).parent / "fixtures" / "notes_25.md"


class TestNotesTool:
    @pytest.fixture(autouse=True)
    def setup(self, tmp_path: Path):
        self.notes_path = tmp_path / "sub" / "notes.md"
        self.notes_path.unlink(missing_ok=True)
        self.zone_info = ZoneInfo("Europe/Paris")

    def test_make_notes_tools_raises_when_path_not_file(self, tmp_path):

        with pytest.raises(
            ToolRegistrationError, match="notes_path does not specify a file"
        ):
            make_notes_tools(notes_path=str(tmp_path), zone_info=self.zone_info)

    def test_recall_returns_no_notes_yet_when_file_not_existing(self, tmp_path):
        recall, _ = make_notes_tools(
            notes_path=str(tmp_path / "sub" / "unexisting_note.md"),
            zone_info=self.zone_info,
        )
        value = recall()
        assert value == "No notes yet."

    def test_recall_returns_the_last_20_notes(self):
        recall, _ = make_notes_tools(
            notes_path=str(NOTES_25_FIXTURE), zone_info=self.zone_info
        )
        result = recall()

        # The 20 kept notes run from note 06 to the end of the file, unchanged.
        fixture = NOTES_25_FIXTURE.read_text(encoding="utf-8")
        last_20_notes = fixture[fixture.index("## 2026-11-25 12:10") :]
        assert result == (
            "Showing the 20 newest of 25 notes. 5 older notes are left out.\n\n"
            + last_20_notes
        )

    def test_recall_returns_every_note_when_fewer_than_20(self):
        file_content = (
            "## 2026-12-17 13:40\n\nMy first note.\n\n"
            "## 2026-12-18 08:12\n\nMy second note.\nOn 2 lines.\n\n"
            "## 2026-12-20 12:15\n\nMy third note."
        )
        self.notes_path.parent.mkdir(parents=True, exist_ok=True)
        self.notes_path.write_text(file_content, encoding="utf-8")

        recall, _ = make_notes_tools(
            notes_path=str(self.notes_path), zone_info=self.zone_info
        )

        # No note is left out, so recall adds no message about older notes.
        assert recall() == file_content

    def test_recall_drops_the_oldest_notes_past_the_character_limit(self):
        # 15 notes of about 1,030 characters each: only the newest 7 fit in 8,000.
        notes = [
            f"## 2026-12-{day:02d} 10:00\n\nNote {day:02d} " + "x" * 1000
            for day in range(1, 16)
        ]
        self.notes_path.parent.mkdir(parents=True, exist_ok=True)
        self.notes_path.write_text("\n\n".join(notes), encoding="utf-8")

        recall, _ = make_notes_tools(
            notes_path=str(self.notes_path), zone_info=self.zone_info
        )
        result = recall()

        notes_text = result.split("\n\n", 1)[1]
        assert len(notes_text) <= MAX_CHARS_READ
        assert result.startswith(
            "Showing the 7 newest of 15 notes. 8 older notes are left out.\n\n"
            "## 2026-12-09 10:00\n\nNote 09 "
        )
        assert result.endswith(notes[-1])
        assert "Note 08" not in result

    def test_recall_cuts_a_single_note_longer_than_the_character_limit(self):
        heading = "## 2026-12-01 10:00\n\n"
        self.notes_path.parent.mkdir(parents=True, exist_ok=True)
        self.notes_path.write_text(heading + "y" * 20_000, encoding="utf-8")

        recall, _ = make_notes_tools(
            notes_path=str(self.notes_path), zone_info=self.zone_info
        )
        result = recall()

        # The newest note is cut, not dropped, and keeps its date heading.
        message = "The newest note is too long, so its end is cut.\n\n"
        assert result.startswith(message + heading)
        assert len(result) == len(message) + MAX_CHARS_READ

    def test_remember_append_note_with_date(self):

        # delete file first to ensure remember correctly creates missing notes file
        self.notes_path.unlink(missing_ok=True)

        now_1 = datetime.datetime(2026, 12, 17, 13, 40, tzinfo=self.zone_info)
        _, remember = make_notes_tools(
            notes_path=str(self.notes_path),
            get_now=lambda: now_1,
            zone_info=self.zone_info,
        )
        remember("My first note !")

        now_2 = datetime.datetime(2026, 12, 18, 8, 12, 30, tzinfo=self.zone_info)
        _, remember = make_notes_tools(
            notes_path=str(self.notes_path),
            get_now=lambda: now_2,
            zone_info=self.zone_info,
        )
        remember("My second note !")

        expected_content = "## 2026-12-17 13:40\n\nMy first note !\n\n## 2026-12-18 08:12\n\nMy second note !"
        with open(self.notes_path, "r") as f:
            content = f.read()
            assert content == expected_content

    def test_remember_then_recall_keeps_a_multi_line_note_intact(self):
        now = datetime.datetime(2026, 12, 18, 14, 32, tzinfo=self.zone_info)
        recall, remember = make_notes_tools(
            notes_path=str(self.notes_path),
            get_now=lambda: now,
            zone_info=self.zone_info,
        )
        text = (
            "The plumber comes on Tuesday at 9.\n"
            "Ask him about the leak under the sink.\n"
            "\n"
            "He charges 80 euros an hour."
        )

        remember(text)

        assert recall() == f"## 2026-12-18 14:32\n\n{text}"

    def test_remember_escapes_lines_that_start_with_a_hash(self):
        now = datetime.datetime(2026, 12, 18, 14, 32, tzinfo=self.zone_info)
        recall, remember = make_notes_tools(
            notes_path=str(self.notes_path),
            get_now=lambda: now,
            zone_info=self.zone_info,
        )

        remember("# Ideas\n## 2026-01-01 08:00\nA fake older note.\nUse ## for titles.")

        content = self.notes_path.read_text(encoding="utf-8")
        assert content == (
            "## 2026-12-18 14:32\n\n"
            "\\# Ideas\n"
            "\\## 2026-01-01 08:00\n"
            "A fake older note.\n"
            "Use ## for titles."
        )
        # The escaped line no longer splits the note: recall sees one date heading.
        headings = re.findall(NEW_NOTE_LINE_PATTERN, recall(), flags=re.MULTILINE)
        assert headings == ["## 2026-12-18 14:32"]

    @pytest.mark.parametrize("text", ["", "   \n\t  "], ids=["empty", "whitespace"])
    def test_remember_rejects_an_empty_text_and_writes_nothing(self, text):
        _, remember = make_notes_tools(
            notes_path=str(self.notes_path), zone_info=self.zone_info
        )

        with pytest.raises(ToolError):
            remember(text)

        assert not self.notes_path.exists()
        assert not self.notes_path.parent.exists()
