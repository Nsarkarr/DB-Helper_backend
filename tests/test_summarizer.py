from __future__ import annotations

from app.display import DisplayColumn
from app.summarizer import build_summary


def column(
    name: str,
    label: str,
    format_name: str,
    index: int,
) -> DisplayColumn:
    return DisplayColumn(
        name=name,
        source_name=name,
        label=label,
        type="text",
        format=format_name,
        nullable=True,
        index=index,
    )


REGION = column("region", "Region", "text", 0)
TOTAL = column("total_sales", "Total Sales", "currency", 1)
MONTH = column("month", "Month", "date", 0)


def test_no_rows() -> None:
    summary = build_summary(
        question="Total sales",
        columns=[REGION, TOTAL],
        rows=[],
        row_count=0,
        truncated=False,
    )
    assert summary == "No matching data was found."


def test_single_row_lists_fields() -> None:
    summary = build_summary(
        question="Total sales",
        columns=[REGION, TOTAL],
        rows=[{"region": "North", "total_sales": 1000}],
        row_count=1,
        truncated=False,
    )
    assert summary == "One row was returned: Region is North; Total Sales is $1,000.00."


def test_highest_and_lowest() -> None:
    summary = build_summary(
        question="Total sales by region",
        columns=[REGION, TOTAL],
        rows=[
            {"region": "North", "total_sales": 300},
            {"region": "South", "total_sales": 100},
        ],
        row_count=2,
        truncated=False,
    )
    assert summary == (
        "Returned 2 rows. The highest total sales is $300.00 for North, "
        "and the lowest is $100.00 for South."
    )


def test_equal_values() -> None:
    summary = build_summary(
        question="Total sales by region",
        columns=[REGION, TOTAL],
        rows=[
            {"region": "North", "total_sales": 100},
            {"region": "South", "total_sales": 100},
        ],
        row_count=2,
        truncated=False,
    )
    assert summary == (
        "Returned 2 rows. Total Sales is $100.00 for every region shown."
    )


def test_truncated_result_is_labelled() -> None:
    summary = build_summary(
        question="Total sales by region",
        columns=[REGION, TOTAL],
        rows=[
            {"region": "North", "total_sales": 300},
            {"region": "South", "total_sales": 100},
        ],
        row_count=2,
        truncated=True,
    )
    assert summary.endswith("Results are limited to the first 2 rows.")


def test_numeric_only_range() -> None:
    summary = build_summary(
        question="Order totals",
        columns=[TOTAL],
        rows=[{"total_sales": 100}, {"total_sales": 250}],
        row_count=2,
        truncated=False,
    )
    assert summary == (
        "Returned 2 rows. Total Sales ranges from $100.00 to $250.00."
    )


def test_date_labels_are_humanized() -> None:
    summary = build_summary(
        question="Monthly revenue",
        columns=[MONTH, TOTAL],
        rows=[
            {"month": "2026-11-01", "total_sales": 300},
            {"month": "2026-10-01", "total_sales": 100},
        ],
        row_count=2,
        truncated=False,
    )
    assert "for Nov 2026" in summary
    assert "for Oct 2026" in summary


def test_null_category_is_skipped() -> None:
    summary = build_summary(
        question="Total sales by region",
        columns=[REGION, TOTAL],
        rows=[
            {"region": None, "total_sales": 9999},
            {"region": "South", "total_sales": 100},
            {"region": "North", "total_sales": 300},
        ],
        row_count=3,
        truncated=False,
    )
    assert "for North" in summary
    assert "for South" in summary
    assert "—" not in summary
