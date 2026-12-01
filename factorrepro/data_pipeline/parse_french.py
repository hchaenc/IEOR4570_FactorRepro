"""Owner: A. Parse Ken French Data Library CSV text into a clean monthly table.

The files are not plain CSVs: they start with free-text description lines, then hold several blocks
(for portfolio files: value-weighted monthly, equal-weighted monthly, annual, number of firms, ...;
for factor files: monthly, then annual). Each block is a header line starting with "," followed by
data rows whose first field is a date (YYYYMM for monthly, YYYY for annual).

Output: a DataFrame indexed by a monthly PeriodIndex named "month", one float column per series,
values in PERCENT exactly as published, -99.99 / -999 turned into NaN.
"""

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

MISSING_VALUES = (-99.99, -999.0)
MONTHLY_DATE = re.compile(r"^\d{6}$")
ANNUAL_DATE = re.compile(r"^\d{4}$")
CRSP_VINTAGE = re.compile(r"using the (\d{6}) CRSP database", re.IGNORECASE)


class FrenchParseError(ValueError):
    """The file does not have the structure we expect; never return a partial table silently."""


@dataclass
class Block:
    title: str  # nearest non-empty text line above the header ("" if none)
    columns: list[str]
    rows: list[list[str]] = field(default_factory=list)

    @property
    def is_monthly(self) -> bool:
        return bool(self.rows) and all(MONTHLY_DATE.match(r[0]) for r in self.rows)


@dataclass
class ParsedFile:
    table: pd.DataFrame
    block_title: str
    crsp_vintage: str | None  # e.g. "202409", from "created ... using the 202409 CRSP database"


def _split_blocks(text: str) -> list[Block]:
    blocks: list[Block] = []
    current: Block | None = None
    last_text = ""
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            current = None  # a blank line ends the current block
            continue
        fields = [f.strip() for f in line.split(",")]
        if line.startswith(","):
            current = Block(title=last_text, columns=fields[1:])
            blocks.append(current)
            continue
        if current is not None and (MONTHLY_DATE.match(fields[0]) or ANNUAL_DATE.match(fields[0])):
            current.rows.append(fields)
            continue
        if current is not None and len(fields) == len(current.columns) + 1:
            # Looks like a data row but the date is malformed: fail loudly instead of cutting the block short.
            raise FrenchParseError(f"bad date {fields[0]!r} in block {current.title!r}")
        current = None
        last_text = line
    return blocks


WEIGHTED_SECTIONS = {"value_weighted_monthly": "value weight", "equal_weighted_monthly": "equal weight"}


def _select_block(blocks: list[Block], section: str) -> Block:
    if section in WEIGHTED_SECTIONS:
        key = WEIGHTED_SECTIONS[section]
        wanted = [b for b in blocks if key in b.title.lower() and "monthly" in b.title.lower()]
        label = key.title() + "ed ... Monthly"
        if not wanted:
            titles = [b.title for b in blocks]
            raise FrenchParseError(f"no '{label}' block found; blocks seen: {titles}")
        if len(wanted) > 1:
            raise FrenchParseError(f"{len(wanted)} '{label}' blocks found, expected 1")
        return wanted[0]
    if section == "monthly_factors":
        # Factor files: the monthly block comes first; annual blocks use YYYY dates.
        wanted = [b for b in blocks if b.is_monthly]
        if not wanted:
            raise FrenchParseError("no monthly (YYYYMM) factor block found")
        return wanted[0]
    raise FrenchParseError(f"unknown section {section!r}")


def _to_frame(block: Block) -> pd.DataFrame:
    if not block.rows:
        raise FrenchParseError(f"block {block.title!r} has no data rows")
    bad = [r[0] for r in block.rows if not MONTHLY_DATE.match(r[0])]
    if bad:
        raise FrenchParseError(f"block {block.title!r} has non-YYYYMM dates, e.g. {bad[:3]}")
    width = len(block.columns)
    for r in block.rows:
        if len(r) - 1 != width:
            raise FrenchParseError(f"row {r[0]} has {len(r) - 1} values, header has {width}")
    bad_month = [r[0] for r in block.rows if not 1 <= int(r[0][4:]) <= 12]
    if bad_month:
        raise FrenchParseError(f"block {block.title!r} has impossible months, e.g. {bad_month[:3]}")
    try:
        months = pd.PeriodIndex([pd.Period(year=int(r[0][:4]), month=int(r[0][4:]), freq="M") for r in block.rows],
                                name="month")
    except ValueError as e:
        raise FrenchParseError(f"invalid month in block {block.title!r}: {e}") from e
    if months.has_duplicates:
        raise FrenchParseError(f"duplicate months in block {block.title!r}")
    if not months.is_monotonic_increasing:
        raise FrenchParseError(f"months not in increasing order in block {block.title!r}")
    try:
        values = np.array([[float(v) for v in r[1:]] for r in block.rows])
    except ValueError as e:
        raise FrenchParseError(f"non-numeric value in block {block.title!r}: {e}") from e
    for m in MISSING_VALUES:
        values[np.isclose(values, m)] = np.nan
    return pd.DataFrame(values, index=months, columns=block.columns)


def parse_french_csv(text: str, section: str) -> ParsedFile:
    """Parse one Ken French CSV (its text, already decoded) and keep only `section`."""
    blocks = _split_blocks(text)
    if not blocks:
        raise FrenchParseError("no data blocks found")
    block = _select_block(blocks, section)
    vintage = CRSP_VINTAGE.search(text)
    title = block.title if section in WEIGHTED_SECTIONS else "first monthly (YYYYMM) block"
    return ParsedFile(table=_to_frame(block), block_title=title,
                      crsp_vintage=vintage.group(1) if vintage else None)
