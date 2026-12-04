"""Presentation helpers for the loan pricing dashboard.

Series colours come from the theme in ``.streamlit/config.toml``. The palettes
declared here are *status* palettes: they encode a state (risk tier, pricing
status, data quality) rather than a series, they are always drawn next to a
visible label, and they are never reused as a series colour.
"""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

RISK_TIERS = ["Low", "Medium", "High"]

TIER_COLORS = {"Low": "#0ca30c", "Medium": "#fab219", "High": "#d03b3b"}

PRICING_STATUS_COLORS = {
    "Aligned": "#0ca30c",
    "Over-priced": "#ec835a",
    "Under-priced": "#d03b3b",
    "Zero-rate review": "#64748b",
    "Not comparable": "#94a3b8",
}

QUALITY_STATUS_COLORS = {
    "Critical": "#d03b3b",
    "Warning": "#fab219",
    "Info": "#3b82f6",
    "Complete": "#0ca30c",
    "By design": "#64748b",
}

BADGE_COLORS = {
    "Critical": "red",
    "Warning": "orange",
    "Info": "blue",
    "Complete": "green",
    "By design": "gray",
    "Informative missingness": "orange",
    "No material difference": "green",
    "Not testable": "gray",
}

STATUS_ICONS = {
    "Critical": ":material/error:",
    "Warning": ":material/warning:",
    "Info": ":material/info:",
    "Complete": ":material/check_circle:",
    "By design": ":material/rule:",
    "Informative missingness": ":material/priority_high:",
    "No material difference": ":material/check_circle:",
    "Not testable": ":material/help:",
}

MISSING_PLACEHOLDER = "—"
NOT_DISCLOSED = "Not disclosed"


def _value_axis(title: str = "", number_format: str = "") -> alt.Axis:
    """A recessive value axis: faint grid, no domain rule, no ticks."""

    options: dict[str, object] = {
        "grid": True,
        "gridOpacity": 0.16,
        "domain": False,
        "ticks": False,
        "labelPadding": 6,
        "title": title or None,
    }
    if number_format:
        options["format"] = number_format
    return alt.Axis(**options)


def _category_axis(
    title: str = "", label_angle: int | None = None, label_limit: int = 0
) -> alt.Axis:
    options: dict[str, object] = {
        "grid": False,
        "domain": False,
        "ticks": False,
        "labelPadding": 6,
        "labelLimit": label_limit,
        "title": title or None,
    }
    if label_angle is not None:
        options["labelAngle"] = label_angle
    return alt.Axis(**options)


def percent(value: float, digits: int = 2) -> str:
    if pd.isna(value):
        return MISSING_PLACEHOLDER
    return f"{value:.{digits}%}"


def count(value: float) -> str:
    if pd.isna(value):
        return MISSING_PLACEHOLDER
    return f"{value:,.0f}"


def rate(value: float) -> str:
    if pd.isna(value):
        return MISSING_PLACEHOLDER
    return f"{value:.2f}%"


def points(value: float) -> str:
    if pd.isna(value):
        return MISSING_PLACEHOLDER
    return f"{value:+.2f} pp"


def status_badge(status: str) -> None:
    st.badge(
        status,
        icon=STATUS_ICONS.get(status),
        color=BADGE_COLORS.get(status, "gray"),
    )


def _color(field: str, palette: dict[str, str], title: str | None = None, legend: bool = False):
    domain = [key for key in palette]
    return alt.Color(
        f"{field}:N",
        scale=alt.Scale(domain=domain, range=[palette[key] for key in domain]),
        legend=alt.Legend(title=title) if legend else None,
    )


def category_bar(
    data: pd.DataFrame,
    category: str,
    value: str,
    *,
    category_title: str = "",
    value_title: str = "",
    sort: list[str] | None = None,
    palette: dict[str, str] | None = None,
    percent_axis: bool = False,
    height: int = 250,
) -> alt.Chart:
    """Vertical bars for magnitude across a small, explicitly ordered set of categories."""

    value_format = ".1%" if percent_axis else ",.0f"
    encoding = {
        "x": alt.X(
            f"{category}:N",
            sort=sort,
            axis=_category_axis(category_title, label_angle=0),
        ),
        "y": alt.Y(
            f"{value}:Q",
            axis=_value_axis(value_title, value_format),
        ),
        "tooltip": [
            alt.Tooltip(f"{category}:N", title=category_title or category),
            alt.Tooltip(f"{value}:Q", title=value_title or value, format=value_format),
        ],
    }
    if palette is not None:
        encoding["color"] = _color(category, palette)
    return (
        alt.Chart(data)
        .mark_bar(cornerRadiusEnd=4, size=38)
        .encode(**encoding)
        .properties(height=height)
    )


def ranked_bar(
    data: pd.DataFrame,
    category: str,
    value: str,
    *,
    category_title: str = "",
    value_title: str = "",
    percent_axis: bool = False,
    height: int = 320,
    sort_descending: bool = True,
) -> alt.Chart:
    """Horizontal bars: the right form when category labels are long or numerous."""

    value_format = ".1%" if percent_axis else ",.3f"
    return (
        alt.Chart(data)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            y=alt.Y(
                f"{category}:N",
                sort="-x" if sort_descending else "x",
                axis=_category_axis(category_title, label_limit=260),
            ),
            x=alt.X(
                f"{value}:Q",
                axis=_value_axis(value_title, value_format),
            ),
            tooltip=[
                alt.Tooltip(f"{category}:N", title=category_title or category),
                alt.Tooltip(f"{value}:Q", title=value_title or value, format=value_format),
            ],
        )
        .properties(height=height)
    )


def trend_line(
    data: pd.DataFrame,
    category: str,
    value: str,
    *,
    category_title: str = "",
    value_title: str = "",
    percent_axis: bool = True,
    height: int = 250,
) -> alt.Chart:
    """Change over an ordered sequence of periods."""

    value_format = ".1%" if percent_axis else ",.0f"
    order = list(data[category].astype(str))
    return (
        alt.Chart(data)
        .mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=70, filled=True))
        .encode(
            x=alt.X(
                f"{category}:N",
                sort=order,
                axis=_category_axis(category_title, label_angle=0),
            ),
            y=alt.Y(
                f"{value}:Q",
                axis=_value_axis(value_title, value_format),
            ),
            tooltip=[
                alt.Tooltip(f"{category}:N", title=category_title or category),
                alt.Tooltip(f"{value}:Q", title=value_title or value, format=value_format),
            ],
        )
        .properties(height=height)
    )


def reference_line(maximum: float = 1.0) -> alt.Chart:
    """A recessive 45-degree guide for ROC and calibration plots."""

    guide = pd.DataFrame({"x": [0.0, maximum], "y": [0.0, maximum]})
    return (
        alt.Chart(guide)
        .mark_line(strokeDash=[4, 4], strokeWidth=1.5, color="#94a3b8", opacity=0.9)
        .encode(x="x:Q", y="y:Q")
    )


def diagnostic_line(
    data: pd.DataFrame,
    x: str,
    y: str,
    *,
    x_title: str,
    y_title: str,
    maximum: float = 1.0,
    with_points: bool = False,
    height: int = 300,
) -> alt.LayerChart:
    """A single measured curve against its 45-degree reference."""

    mark = (
        {"strokeWidth": 2, "point": alt.OverlayMarkDef(size=70, filled=True)}
        if with_points
        else {"strokeWidth": 2}
    )
    axis_format = ".1%" if maximum <= 0.2 else ".0%"
    curve = (
        alt.Chart(data)
        .mark_line(**mark)
        .encode(
            x=alt.X(
                f"{x}:Q",
                scale=alt.Scale(domain=[0, maximum], nice=False),
                axis=_value_axis(x_title, axis_format),
            ),
            y=alt.Y(
                f"{y}:Q",
                scale=alt.Scale(domain=[0, maximum], nice=False),
                axis=_value_axis(y_title, axis_format),
            ),
            tooltip=[
                alt.Tooltip(f"{x}:Q", title=x_title, format=".2%"),
                alt.Tooltip(f"{y}:Q", title=y_title, format=".2%"),
            ],
        )
    )
    return (reference_line(maximum) + curve).properties(height=height)


def grouped_bar(
    data: pd.DataFrame,
    category: str,
    value: str,
    series: str,
    *,
    category_title: str = "",
    value_title: str = "",
    series_title: str = "",
    palette: dict[str, str] | None = None,
    series_order: list[str] | None = None,
    percent_axis: bool = True,
    height: int = 280,
) -> alt.Chart:
    """Two labelled series side by side, with a legend so identity is never colour alone."""

    value_format = ".1%" if percent_axis else ",.0f"
    color = (
        _color(series, palette, title=series_title or None, legend=True)
        if palette
        else alt.Color(
            f"{series}:N",
            sort=series_order,
            legend=alt.Legend(title=series_title or None),
        )
    )
    return (
        alt.Chart(data)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            x=alt.X(
                f"{category}:N",
                axis=_category_axis(category_title, label_angle=0),
            ),
            xOffset=alt.XOffset(f"{series}:N", sort=series_order),
            y=alt.Y(
                f"{value}:Q",
                axis=_value_axis(value_title, value_format),
            ),
            color=color,
            tooltip=[
                alt.Tooltip(f"{category}:N", title=category_title or category),
                alt.Tooltip(f"{series}:N", title=series_title or series),
                alt.Tooltip(f"{value}:Q", title=value_title or value, format=value_format),
            ],
        )
        .properties(height=height)
    )


def chart_card(
    title: str,
    chart: alt.Chart | alt.LayerChart,
    caption: str = "",
    *,
    stretch: bool = False,
) -> None:
    """A titled, bordered card holding one chart."""

    with st.container(border=True, height="stretch" if stretch else "content"):
        st.markdown(f"**{title}**")
        st.altair_chart(chart, width="stretch")
        if caption:
            st.caption(caption)


def table(data: pd.DataFrame, **kwargs) -> None:
    """A dataframe that shows an em dash for empty cells instead of a blank gap."""

    st.dataframe(data, hide_index=True, placeholder=MISSING_PLACEHOLDER, **kwargs)
