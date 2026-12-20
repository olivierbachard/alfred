import datetime
import os
import re
from collections.abc import Callable
from pathlib import Path
from zoneinfo import ZoneInfo

from alfred.agent.tools import ToolError, ToolRegistrationError

NEW_NOTE_LINE_PATTERN = r"^## \d{4}-\d{2}-\d{2} \d{2}:\d{2}$"
MAX_NOTES_READ = 20
MAX_CHARS_READ = 8_000


def make_notes_tools(
    notes_path: str,
    zone_info: ZoneInfo,
    get_now: Callable[[], datetime.datetime] | None = None,
):

    file_path = Path(notes_path).expanduser()
    if file_path.exists() and not os.path.isfile(file_path):
        raise ToolRegistrationError(f"notes_path does not specify a file : {file_path}")

    if get_now is None:
        get_now = lambda: datetime.datetime.now(datetime.UTC)

    def recall() -> str:
        """Return the notes the user asked you to remember, oldest first.
        Use it when the user asks what you remember, what they told you before,
        or about a person, event, or plan they may have mentioned. Each note
        starts with the date and time it was saved. Returns the last 20 notes.
        """
        if not file_path.exists():
            return "No notes yet."

        notes: list[str] = []
        with open(file_path, "r", encoding="utf-8") as file:
            buffer: list[str] = []
            for line in file:
                # start of a new note
                if re.search(NEW_NOTE_LINE_PATTERN, line):
                    if buffer:
                        notes.append("".join(buffer))
                    buffer = [line]
                    continue
                buffer.append(line)

            if buffer:
                notes.append("".join(buffer))

        if not notes:
            return "No notes yet."

        return _format_recall(notes)

    def remember(text: str):
        """Save a note so you can recall it in a later conversation.
        Use it when the user asks you to remember, note, or not forget something.
        Pass the fact in plain words, for example "The plumber comes on Tuesday
        at 9". The date and time are added for you.
        """

        stripped_text = text.strip()
        if not stripped_text:
            raise ToolError("Cannot remember an empty note.")

        file_path.parent.mkdir(parents=True, exist_ok=True)

        lines = stripped_text.splitlines()
        escaped_lines = []
        for line in lines:
            if line.startswith("#"):
                escaped_lines.append(f"\\{line}")
                continue
            escaped_lines.append(line)

        escaped_text = "\n".join(escaped_lines)

        with open(file_path, "a", encoding="utf-8") as file:
            now = get_now().astimezone(zone_info)
            separator = "\n\n" if file.tell() > 0 else ""
            note = f"## {now.strftime('%Y-%m-%d %H:%M')}\n\n{escaped_text}"
            file.write(f"{separator}{note}")
            return note

    return recall, remember


def _format_recall(notes: list[str]) -> str:
    """Return the newest notes that fit the limits, with a message if any are cut.

    The message comes on top of MAX_CHARS_READ: the limit applies to the notes.
    """
    kept = _keep_newest_within(notes[-MAX_NOTES_READ:], MAX_CHARS_READ)
    messages: list[str] = []
    left_out = len(notes) - len(kept)
    if left_out:
        messages.append(
            f"Showing the {len(kept)} newest of {len(notes)} notes. "
            f"{left_out} older notes are left out."
        )
    if kept[-1] != notes[-1]:
        messages.append("The newest note is too long, so its end is cut.")

    notes_text = "".join(kept)
    if not messages:
        return notes_text
    return " ".join(messages) + "\n\n" + notes_text


def _keep_newest_within(notes: list[str], max_chars: int) -> list[str]:
    """Return the newest notes whose total length fits in max_chars, oldest first."""
    kept: list[str] = []
    total = 0
    for note in reversed(notes):
        if total + len(note) > max_chars:
            break
        kept.append(note)
        total += len(note)

    if not kept and notes:
        # The newest note alone is too long: cut it rather than return nothing.
        return [notes[-1][:max_chars]]

    kept.reverse()
    return kept
