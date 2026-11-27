"""Compact, shared presentation elements for the operations workspace."""
from html import escape

import streamlit as st


def kpi_card(label, value, note="", *, icon=None):
    """Render an escaped label, value and supporting context."""
    marker = f'<span class="ops-kpi-icon" aria-hidden="true">{escape(icon)}</span>' if icon else ""
    card_class = "ops-kpi ops-kpi-with-icon" if icon else "ops-kpi"
    st.markdown(
        f'<div class="{card_class}">{marker}<span>{escape(str(label))}</span>'
        f'<strong>{escape(str(value))}</strong><small>{escape(str(note))}</small></div>',
        unsafe_allow_html=True,
    )


def panel_heading(title, note=""):
    """Keep panel titles aligned with a secondary label where available."""
    st.markdown(
        f'<div class="ops-panel-heading"><strong>{escape(title)}</strong>'
        f'<span>{escape(note)}</span></div>',
        unsafe_allow_html=True,
    )


def status_badge(label, tone):
    """Render a status with a visible text label."""
    st.markdown(
        f'<span class="ops-status status-{escape(tone, quote=True)}">{escape(label)}</span>',
        unsafe_allow_html=True,
    )


def record_table(columns, rows):
    """Render a compact read-only table with escaped API values."""
    headers = "".join(f'<th scope="col">{escape(name)}</th>' for name in columns)
    body = "".join(
        "<tr>" + "".join(f"<td>{escape(str(value))}</td>" for value in row) + "</tr>"
        for row in rows
    )
    st.markdown(
        f'<div class="ops-records"><table><thead><tr>{headers}</tr></thead>'
        f'<tbody>{body}</tbody></table></div>',
        unsafe_allow_html=True,
    )
