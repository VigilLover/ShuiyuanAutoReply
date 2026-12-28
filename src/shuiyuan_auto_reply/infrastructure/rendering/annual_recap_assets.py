import os
from functools import cache, lru_cache
from importlib.resources import files
from threading import local

from PIL import Image, ImageFont

EXCLUDED_EMOJI_NAMES = frozenset(
    {
        "sheet2_11.png",
        "sheet2_18.png",
        "sheet2_20.png",
        "sheet2_21.png",
        "sheet2_22.png",
        "sheet2_23.png",
    }
)


@cache
def emoji_names() -> tuple[str, ...]:
    directory = files("shuiyuan_auto_reply").joinpath("assets", "annual_emojis")
    packaged = tuple(
        sorted(p.name for p in directory.iterdir() if p.name.endswith(".png"))
    )
    if len(packaged) != 20:
        raise RuntimeError("年度总结表情包不完整")
    names = tuple(name for name in packaged if name not in EXCLUDED_EMOJI_NAMES)
    if not names:
        raise RuntimeError("年度总结可选表情包为空")
    return names


@lru_cache(maxsize=20)
def _emoji(name: str) -> Image.Image:
    with (
        files("shuiyuan_auto_reply")
        .joinpath("assets", "annual_emojis", name)
        .open("rb") as f
    ):
        with Image.open(f) as image:
            return image.convert("RGBA")


def emoji(name: str) -> Image.Image:
    return _emoji(name).copy()


@cache
def font_face(bold: bool) -> tuple[str, int]:
    weight = "Bold" if bold else "Regular"
    custom = os.getenv(f"SHUIYUAN_ANNUAL_FONT_{weight.upper()}")
    path = custom or f"/usr/share/fonts/opentype/noto/NotoSansCJK-{weight}.ttc"
    override = os.getenv("SHUIYUAN_ANNUAL_FONT_INDEX")
    indices = [int(override)] if override else range(32)
    fallback_index: int | None = None
    for index in indices:
        try:
            family, style = ImageFont.truetype(path, 20, index=index).getname()
        except OSError:
            break
        if fallback_index is None:
            fallback_index = index
        if family == "Noto Sans CJK SC" and style == weight:
            return path, index
    if custom and fallback_index is not None:
        return path, fallback_index
    raise RuntimeError(
        f"无法加载 Noto Sans CJK SC {weight}，请检查字体路径及索引 {path}"
    )


_fonts = local()


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    if not hasattr(_fonts, "get"):

        @lru_cache(maxsize=64)
        def get(size, bold):
            path, index = font_face(bold)
            return ImageFont.truetype(path, size, index=index)

        _fonts.get = get
    return _fonts.get(size, bold)
