"""Pydantic contracts used both as LLM tool schemas and runtime validators."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Country = Literal["france", "italy", "spain"]
City = Literal[
    "moscow", "saint_petersburg", "ekaterinburg", "kazan", "nizhny_novgorod",
    "novosibirsk", "omsk", "rostov_on_don", "rostov_unspecified", "samara", "stavropol",
]
CITY_NAMES = {
    "moscow": "Москва", "saint_petersburg": "Санкт-Петербург",
    "ekaterinburg": "Екатеринбург", "kazan": "Казань",
    "nizhny_novgorod": "Нижний Новгород", "novosibirsk": "Новосибирск", "omsk": "Омск",
    "rostov_on_don": "Ростов-на-Дону", "rostov_unspecified": "Ростов (город не уточнён)",
    "samara": "Самара", "stavropol": "Ставрополь",
}


class StrictArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")


class VisaStatisticsArgs(StrictArguments):
    """Arguments for aggregated analytics on local case reports."""

    country: Country = Field(description="Country slug: france, italy, spain.")
    city: City | None = Field(
        default=None,
        description="Optional filing city slug. Omit if unspecified: aggregate over ALL cities; do NOT ask for a city.",
    )
    period_days: int = Field(
        default=90, ge=30, le=365,
        description="Lookback period in days (30..365); default 90.",
    )


class VisaRequirementsArgs(StrictArguments):
    """Arguments for reference links and an unverified document checklist."""

    country: Country = Field(description="Country slug: france, italy, spain.")
    city: City | None = Field(
        default=None,
        description="Optional filing city slug. If not given, omit it; do NOT ask the user to clarify.",
    )


class SearchVisaCasesArgs(StrictArguments):
    """Arguments for searching de-identified local case reports."""

    country: Country = Field(description="Country slug: france, italy, spain.")
    city: City | None = Field(
        default=None,
        description="Optional filing city. When absent, search ALL cities in the country. Never ask just to fill this.",
    )
    had_schengen_before: bool | None = Field(
        default=None, description="Optional prior Schengen experience. Omit if unknown; search both values."
    )
    limit: int = Field(default=3, ge=1, le=5, description="Return 1..5 cases.")


TOOL_MODELS = {
    "get_visa_statistics": VisaStatisticsArgs,
    "get_visa_requirements": VisaRequirementsArgs,
    "search_visa_cases": SearchVisaCasesArgs,
}

TOOL_DESCRIPTIONS = {
    "get_visa_statistics": (
        "Summarize locally recorded visa cases by filing date, country and optional city. "
        "Report days to a decision, visa issuance and passport receipt as separate metrics. "
        "Report the available sample size for each duration. Telegram reports are a "
        "convenience sample and must never be used to predict approval or availability. "
        "Use for questions about observed timelines, not official requirements."
    ),
    "get_visa_requirements": (
        "Return official portal links and an illustrative UNVERIFIED generic document "
        "checklist for a short-stay tourist visa. Use for questions about documents "
        "and application steps, not for forecasts, statistics or stories. Country-specific "
        "requirements and appointment availability are NOT checked live."
    ),
    "search_visa_cases": (
        "Search de-identified applicant reports by country, optional city and known prior "
        "Schengen experience. Returns 1–5 examples, without links to individual messages. "
        "When only the country is given, search all cases in that country. Do NOT ask the user for the city first. "
        "No example establishes an official requirement or a general processing time."
    ),
}


def tool_specifications() -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": TOOL_DESCRIPTIONS[name],
                "parameters": model.model_json_schema(),
            },
        }
        for name, model in TOOL_MODELS.items()
    ]
