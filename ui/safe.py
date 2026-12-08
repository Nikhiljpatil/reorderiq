"""Sanitising of user-derived text before display."""
from __future__ import annotations

import html
import re

_SPECIAL = re.compile(r"([\\`*_{}\[\]()<>#+\-.!|~$:=])")
_ZERO_WIDTH = "​"


def plain(text: object) -> str:
    """Single-line text with control characters removed, for plain-text widgets."""
    return "".join(ch if ch.isprintable() else " " for ch in str(text))


def md(text: object) -> str:
    """Escape for st.markdown and friends: no links, images, HTML or directives."""
    value = plain(text).replace("://", ":" + _ZERO_WIDTH + "//")
    value = re.sub(r"(?i)(www)\.", lambda m: m.group(1) + _ZERO_WIDTH + ".", value)
    value = value.replace("@", _ZERO_WIDTH + "@")
    return _SPECIAL.sub(r"\\\1", value)


def chart_text(text: object) -> str:
    """Plotly renders some HTML tags in titles, so entity-escape them."""
    return html.escape(plain(text))
