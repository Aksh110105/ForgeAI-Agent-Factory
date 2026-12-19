"""Central Tool Registry and strict relevance-based tool selector.

Ensures ForgeAI attaches ONLY the tools a brief + document folder genuinely require
(e.g. never attaching weather_api to an HR or procurement agent).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

from src.tools.calculator import calculate
from src.tools.csv_lookup import csv_lookup
from src.tools.date_tool import get_current_date
from src.tools.weather_api import get_weather


@dataclass(frozen=True)
class ToolSpec:
    """Declarative metadata for a tool in ForgeAI's registry."""
    name: str
    description: str
    parameters: Dict[str, str]
    trigger_keywords: tuple[str, ...]
    requires_csv: bool = False


TOOL_REGISTRY: Dict[str, ToolSpec] = {
    "csv_lookup": ToolSpec(
        name="csv_lookup",
        description="Search CSV tables (catalogues, spare parts, directories, inventories) by ID, name, or keyword.",
        parameters={"query": "str", "column": "Optional[str]", "max_results": "int"},
        trigger_keywords=(
            "csv", "catalogue", "catalog", "inventory", "spares", "spare parts",
            "part number", "sku", "vendor", "price list", "stock", "table", "directory",
        ),
        requires_csv=True,
    ),
    "calculator": ToolSpec(
        name="calculator",
        description="Safely evaluate mathematical expressions for pricing, totals, discounts, lead times, and quantities.",
        parameters={"expr": "str"},
        trigger_keywords=(
            "calculate", "calculation", "calculator", "compute", "unit cost", "total cost",
            "price", "pricing", "discount", "quote", "sum", "budget", "cost estimate",
            "margin", "surcharge", "arithmetic", "formula",
        ),
    ),
    "weather_api": ToolSpec(
        name="weather_api",
        description="Fetch live current weather (temperature, wind speed) for a city or coordinates via Open-Meteo.",
        parameters={"location": "str", "latitude": "Optional[float]", "longitude": "Optional[float]"},
        trigger_keywords=(
            "weather", "forecast", "temperature", "wind speed", "meteorology",
            "storm", "rain", "climate", "sea weather", "port weather",
        ),
    ),
    "date_tool": ToolSpec(
        name="date_tool",
        description="Return the current UTC date, weekday, or date offset for live deadline/schedule queries.",
        parameters={"days_offset": "int"},
        trigger_keywords=(
            "today's date", "current date", "live date", "days until", "current time",
            "deadline from today", "schedule today", "expiry check", "real-time date",
        ),
    ),
}


def select_tools_for_brief(
    brief: str,
    must_answer: Sequence[str] = (),
    doc_filenames: Sequence[str] = (),
) -> List[str]:
    """Deterministically select ONLY the tools justified by the brief, topics, and document types."""
    combined = f"{brief} {' '.join(must_answer)}".lower()
    has_csv = any(name.lower().endswith(".csv") for name in doc_filenames)
    selected: List[str] = []

    for name, spec in TOOL_REGISTRY.items():
        keyword_hit = any(kw in combined for kw in spec.trigger_keywords)
        if spec.requires_csv:
            # Attach csv_lookup only when CSV files actually exist AND brief/docs imply lookup
            if has_csv and (keyword_hit or "query" in combined or "lookup" in combined or "data" in combined):
                selected.append(name)
        else:
            if keyword_hit:
                selected.append(name)

    return selected


def execute_tool(
    tool_name: str,
    arguments: Dict[str, Any],
    docs_dir: Optional[str | Path] = None,
) -> Any:
    """Execute a registered tool safely by name."""
    if tool_name not in TOOL_REGISTRY:
        raise ValueError(f"Unknown tool: {tool_name}")

    if tool_name == "csv_lookup":
        if docs_dir is None:
            raise ValueError("csv_lookup requires docs_dir context.")
        return csv_lookup(
            query=str(arguments.get("query", "")),
            docs_dir=docs_dir,
            column=arguments.get("column"),
            max_results=int(arguments.get("max_results", 5)),
        )
    if tool_name == "calculator":
        return calculate(str(arguments.get("expr", "")))
    if tool_name == "weather_api":
        return get_weather(
            location=arguments.get("location"),
            latitude=arguments.get("latitude"),
            longitude=arguments.get("longitude"),
        )
    if tool_name == "date_tool":
        return get_current_date(days_offset=int(arguments.get("days_offset", 0)))

    raise ValueError(f"No handler registered for tool: {tool_name}")
