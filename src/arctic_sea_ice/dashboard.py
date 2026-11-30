"""Explore locally generated figures with Streamlit."""

import calendar
from pathlib import Path

import streamlit as st

from arctic_sea_ice.figures import FigureError, load_figures_config


def show_figure(path: Path) -> None:
    if path.is_file():
        st.image(str(path), width="stretch")
    else:
        st.info(f"Figure missing ({path.name}). Run `uv run python -m arctic_sea_ice.figures`.")


def main() -> None:
    st.set_page_config(page_title="Arctic Sea Ice", layout="wide")
    st.title("Arctic sea ice")
    try:
        config = load_figures_config()
    except (OSError, FigureError) as error:
        st.error(f"Could not load figure settings: {error}")
        return

    first, last = config.trend_period
    st.caption(f"OSI SAF satellite record · {first}-{last}")
    month = st.radio(
        "Month", config.months, format_func=lambda m: calendar.month_name[m], horizontal=True
    )
    series, concentration = st.tabs(["Extent and area", "Concentration trend"])
    with series:
        show_figure(config.output_directory / f"seasonal_chart_{month:02d}.png")
    with concentration:
        show_figure(config.output_directory / f"trend_map_{month:02d}.png")


if __name__ == "__main__":
    main()
