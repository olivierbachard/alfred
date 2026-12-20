import os
import tomllib
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from dotenv import load_dotenv

load_dotenv()


PROVIDERS = ("openai_compat", "anthropic")


class ConfigError(Exception):
    pass


@dataclass
class AppConfigTools:
    time_zone: ZoneInfo
    notes_path: str | None


@dataclass
class AppConfig:
    base_url: str
    model: str
    provider: str
    api_key: str | None
    anthropic_api_key: str | None
    tools: AppConfigTools


@cache
def get_config() -> AppConfig:

    config_path = Path(__file__).parent.parent.parent / "config.toml"
    with open(config_path, "rb") as f:
        config = tomllib.load(f)

    provider = config["llm"].get("provider")
    if provider is None:
        raise ConfigError(
            f"Missing 'provider' in [llm] of {config_path}. "
            f"Expected one of: {', '.join(PROVIDERS)}."
        )
    if provider not in PROVIDERS:
        raise ConfigError(
            f"Unknown provider {provider!r} in [llm] of {config_path}. "
            f"Expected one of: {', '.join(PROVIDERS)}."
        )

    tools_section = config.get("tools")
    if tools_section is None:
        raise ConfigError(
            f"Missing [tools] section in {config_path}. "
            "Expected at least 'time_zone', for example 'Europe/Paris'."
        )
    zone_info = parse_time_zone_info(
        config_path=config_path, tools_section=tools_section
    )
    notes_path = tools_section.get("notes_path")

    tools = AppConfigTools(time_zone=zone_info, notes_path=notes_path)

    return AppConfig(
        base_url=config["llm"]["base_url"],
        model=config["llm"]["model"],
        provider=provider,
        api_key=os.getenv("API_KEY"),
        anthropic_api_key=os.getenv("ANTHROPIC_API_KEY"),
        tools=tools,
    )


def parse_time_zone_info(config_path: Path, tools_section: dict[str, Any]) -> ZoneInfo:
    timezone = tools_section.get("time_zone")
    if not timezone:
        raise ConfigError(
            f"Missing 'time_zone' in {config_path}. "
            "Expected an IANA time zone, for example 'Europe/Paris'."
        )

    try:
        zone_info = ZoneInfo(timezone)
    except (ZoneInfoNotFoundError, ValueError, TypeError) as e:
        raise ConfigError(
            f"Invalid time_zone {timezone!r} in {config_path}. "
            "Expected an IANA time zone, for example 'Europe/Paris'."
        ) from e
    else:
        return zone_info
