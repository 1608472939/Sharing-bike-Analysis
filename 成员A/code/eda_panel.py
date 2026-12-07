"""Entry point for member C's Streamlit prototype."""
from pathlib import Path


def render_eda():
    from streamlit.components.v1 import html

    page = Path(__file__).resolve().parents[1] / "results" / "探索分析.html"
    html(page.read_text(encoding="utf-8"), height=830, scrolling=True)


if __name__ == "__main__":
    render_eda()
