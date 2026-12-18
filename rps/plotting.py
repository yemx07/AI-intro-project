"""Matplotlib setup with a Chinese-capable font.

The report and the result figures use Chinese labels, so every plotting helper
goes through :func:`setup_matplotlib` instead of importing pyplot directly.
The font lookup degrades gracefully: on a machine without a CJK font the worst
case is that labels fall back to a sans-serif face (boxes) — never a crash.
"""

from __future__ import annotations

import os

FONT_FILES = [
    r"C:\Windows\Fonts\msyh.ttc",           # Microsoft YaHei
    r"C:\Windows\Fonts\simhei.ttf",         # SimHei
    "/System/Library/Fonts/PingFang.ttc",   # macOS
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
]

CJK_FONTS = [
    "Microsoft YaHei",      # Windows
    "SimHei",               # Windows
    "PingFang SC",          # macOS
    "Heiti SC",             # macOS
    "Noto Sans CJK SC",     # Linux
    "Source Han Sans SC",
    "WenQuanYi Zen Hei",
    "Arial Unicode MS",
]


def setup_matplotlib():
    """Return ``pyplot`` configured for CJK text and headless rendering."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    available = {font.name for font in font_manager.fontManager.ttflist}
    for name in CJK_FONTS:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            break
    else:
        # A stale font cache occasionally hides an installed CJK face; point
        # matplotlib at the file directly rather than showing boxes.
        for candidate in FONT_FILES:
            if os.path.exists(candidate):
                font_manager.fontManager.addfont(candidate)
                family = font_manager.FontProperties(fname=candidate).get_name()
                plt.rcParams["font.sans-serif"] = [family, "DejaVu Sans"]
                break
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.autolayout"] = False
    return plt