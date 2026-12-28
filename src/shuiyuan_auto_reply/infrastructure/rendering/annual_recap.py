"""Flat ice-blue annual recap cards."""

from __future__ import annotations

import random
from collections.abc import Callable
from io import BytesIO

from PIL import Image, ImageDraw, ImageFont

from shuiyuan_auto_reply.domain.annual_recap import AnnualRecap

from .annual_recap_assets import emoji, emoji_names, load_font

FONT_REGULAR = False
FONT_MEDIUM = True
FONT_SEMIBOLD = True
# Style E palette (Flat Ice-Blue + Borderless White + Cerulean/Sky-Blue Sans)
BG_ICE = (240, 247, 255, 255)
WHITE = (255, 255, 255, 255)
BLUE_MAIN = (45, 127, 232, 255)
BLUE_DARK = (30, 92, 180, 255)
BLUE_LIGHT = (104, 165, 238, 255)
BLUE_MUTE = (146, 188, 234, 255)
DIVIDER = (227, 239, 255, 255)
TRACK = (234, 244, 255, 255)
BAR_COLS = [
    (56, 138, 240, 255),
    (104, 170, 245, 255),
    (152, 200, 248, 255),
]


def truncate_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    fnt: ImageFont.FreeTypeFont,
    max_width: int,
) -> str:
    if draw.textlength(text, font=fnt) <= max_width:
        return text
    ellipsis = "…"
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if draw.textlength(text[:mid] + ellipsis, font=fnt) <= max_width:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo].rstrip() + ellipsis


def paste_sticker_clean(
    base: Image.Image,
    sticker: Image.Image,
    target_box: tuple[int, int],
    anchor_br: tuple[int, int],
) -> None:
    sticker.thumbnail(target_box, Image.Resampling.LANCZOS)
    x = anchor_br[0] - sticker.width
    y = anchor_br[1] - sticker.height
    base.alpha_composite(sticker, (x, y))


def draw_header(
    draw: ImageDraw.ImageDraw, data: AnnualRecap, margin: int, width: int, font
) -> None:
    draw.text(
        (margin + 8, 68),
        f"WOLF LUMINE · {data.year} ANNUAL RECAP",
        font=font(21, FONT_SEMIBOLD),
        fill=BLUE_LIGHT,
    )
    name = " ".join((data.display_name or "").split())
    username = " ".join(data.username.split())
    uname = f"@{username}"
    title_f = font(50, FONT_SEMIBOLD)
    sub_f = font(28, FONT_REGULAR)
    if name and name.lower() != username.lower():
        # Ensure name + @username never overflows canvas width
        uname = truncate_text(draw, uname, sub_f, 580)
        sub_w = draw.textlength(uname, font=sub_f)
        max_name_w = int(width - 2 * margin - sub_w - 40)
        name_clean = truncate_text(draw, name, title_f, max(240, max_name_w))
        draw.text((margin + 8, 108), name_clean, font=title_f, fill=BLUE_DARK)
        nw = draw.textlength(name_clean, font=title_f)
        draw.text((margin + 24 + nw, 128), uname, font=sub_f, fill=BLUE_LIGHT)
    else:
        uname_clean = truncate_text(draw, uname, title_f, width - 2 * margin - 16)
        draw.text((margin + 8, 108), uname_clean, font=title_f, fill=BLUE_DARK)


def format_peak_hour(hour: int | None, active_days: int) -> str:
    if hour is None:
        return ""
    if active_days <= 1:
        return f"{hour:02d}:00"
    end_h = (hour + 2) % 24
    return f"{hour:02d}:00 – {end_h:02d}:00"


def render_style_e_zero(
    data: AnnualRecap, sticker: Image.Image, out_path: BytesIO, font, bot, trigger
) -> None:
    """Zero-interaction empty state: warm welcome card in Style E."""
    W, H = 1040, 960
    M = 64
    img = Image.new("RGBA", (W, H), BG_ICE)
    draw = ImageDraw.Draw(img, "RGBA")

    draw_header(draw, data, M, W, font)

    # Single clean borderless white block
    draw.rounded_rectangle((M, 206, W - M, 600), radius=28, fill=WHITE)

    draw.text(
        (M + 44, 248),
        "累计召唤小狼",
        font=font(23, FONT_MEDIUM),
        fill=BLUE_LIGHT,
    )
    hf = font(96, FONT_SEMIBOLD)
    draw.text((M + 40, 282), "0", font=hf, fill=BLUE_LIGHT)
    zw = draw.textlength("0", font=hf)
    draw.text((M + 54 + zw, 340), "次", font=font(32, FONT_MEDIUM), fill=BLUE_MUTE)

    draw.text(
        (M + 224, 294),
        f"{data.year} 年还没收到过你的召唤呢",
        font=font(30, FONT_SEMIBOLD),
        fill=BLUE_DARK,
    )
    draw.text(
        (M + 224, 344),
        "或许我们曾在水源擦肩而过，还没正式打过招呼。",
        font=font(23, FONT_REGULAR),
        fill=BLUE_LIGHT,
    )

    # Soft divider inside white block
    draw.line((M + 44, 424, W - M - 44, 424), fill=DIVIDER, width=2)

    # Minimal 2-line summon guide
    draw.text(
        (M + 44, 452),
        "如何召唤 AI 小狼",
        font=font(22, FONT_SEMIBOLD),
        fill=BLUE_LIGHT,
    )
    guides = [
        ("01", f"回复或发帖输入 @{bot} {trigger}+ 内容，即可聊天或画图"),
        ("02", "输入 【rua】 或 【帮助】，还可以解锁更多小狼互动玩法"),
    ]
    gy = 496
    for idx_s, text in guides:
        draw.text((M + 44, gy), idx_s, font=font(22, FONT_SEMIBOLD), fill=BLUE_MAIN)
        guide_font = fit(font, text, 23, 778, False)
        draw.text(
            (M + 86, gy - 1),
            truncate_text(draw, text, guide_font, 778),
            font=guide_font,
            fill=BLUE_DARK,
        )
        gy += 44

    # Open ice-blue footer area
    draw.text(
        (M + 12, 668),
        "现在喊一声，",
        font=font(30, FONT_MEDIUM),
        fill=BLUE_DARK,
    )
    draw.text(
        (M + 12, 714),
        "让我们的第一条记录从今天开始吧。",
        font=font(30, FONT_MEDIUM),
        fill=BLUE_MAIN,
    )
    draw.text(
        (M + 12, 824),
        f"统计截至：{dotted(data.as_of)}",
        font=font(21, FONT_REGULAR),
        fill=BLUE_MUTE,
    )
    draw.text(
        (M + 12, 860),
        "AI小狼 · 水源社区",
        font=font(21, FONT_REGULAR),
        fill=BLUE_MUTE,
    )

    paste_sticker_clean(
        img,
        sticker,
        target_box=(235, 235),
        anchor_br=(W - 56, H - 48),
    )
    img.convert("RGB").save(out_path, format="PNG", optimize=True)


def render_style_e(
    data: AnnualRecap, sticker: Image.Image, out_path: BytesIO, font, bot, trigger
) -> None:
    """Unified adaptive Style E renderer for 0, 1, few, or many interactions."""
    if data.total_calls <= 0:
        render_style_e_zero(data, sticker, out_path, font, bot, trigger)
        return

    W = 1040
    M = 64
    topics = data.topics[:3]
    n_topics = len(topics)

    # Dynamic height: adapts smoothly to 1, 2, or 3 topics (or 0 if title unavailable)
    stats_top, stats_bot = 206, 488
    H = (900, 1146, 1244, 1340)[n_topics]
    topics_top = 520
    topics_bot = topics_top + 126 + n_topics * 98
    footer_anchor = H - 322

    img = Image.new("RGBA", (W, H), BG_ICE)
    draw = ImageDraw.Draw(img, "RGBA")

    draw_header(draw, data, M, W, font)

    # Block 1: Stats flat white card (no shadow, no border)
    draw.rounded_rectangle((M, stats_top, W - M, stats_bot), radius=28, fill=WHITE)

    # Left: Summon count
    draw.text(
        (M + 44, stats_top + 38),
        "累计召唤小狼",
        font=font(24, FONT_MEDIUM),
        fill=BLUE_LIGHT,
    )
    hs = f"{data.total_calls:,}"
    hf = fit(font, hs, 110, 370)
    draw.text((M + 40, stats_top + 186 - hf.size), hs, font=hf, fill=BLUE_MAIN)
    hw = draw.textlength(hs, font=hf)
    draw.text(
        (M + 54 + hw, stats_top + 146),
        "次",
        font=font(34, FONT_MEDIUM),
        fill=BLUE_LIGHT,
    )

    # Adaptive subtitle under summon count
    peak_str = format_peak_hour(
        data.peak_hour if data.active_days <= 1 else data.peak_window, data.active_days
    )
    if data.active_days <= 1 and dotted(data.first_at):
        sub_meta = f"相遇于 {dotted(data.first_at)}" + (
            f" · {peak_str}" if peak_str else ""
        )
    else:
        sub_meta = f"相伴 {data.active_days} 天" + (
            f" · 高峰 {peak_str}" if peak_str else ""
        )
    draw.text(
        (M + 44, stats_top + 218), sub_meta, font=font(22, FONT_REGULAR), fill=BLUE_MUTE
    )

    # Vertical hairline + Right column (words & images)
    vx = 560
    draw.line((vx, stats_top + 42, vx, stats_bot - 40), fill=DIVIDER, width=2)

    rx = vx + 44
    draw.text(
        (rx, stats_top + 38), "回复总字数", font=font(22, FONT_REGULAR), fill=BLUE_LIGHT
    )
    cs = f"{data.reply_chars:,}"
    sf = fit(font, cs, 50, 280)
    draw.text((rx, stats_top + 120 - sf.size), cs, font=sf, fill=BLUE_DARK)
    cw = draw.textlength(cs, font=sf)
    draw.text(
        (rx + cw + 10, stats_top + 92),
        "字",
        font=font(24, FONT_MEDIUM),
        fill=BLUE_LIGHT,
    )

    draw.text(
        (rx, stats_top + 156), "产出图片", font=font(22, FONT_REGULAR), fill=BLUE_LIGHT
    )
    if data.image_count > 0:
        is_ = f"{data.image_count:,}"
        sf = fit(font, is_, 50, 280)
        draw.text((rx, stats_top + 238 - sf.size), is_, font=sf, fill=BLUE_MAIN)
        iw = draw.textlength(is_, font=sf)
        draw.text(
            (rx + iw + 10, stats_top + 210),
            "张",
            font=font(24, FONT_MEDIUM),
            fill=BLUE_LIGHT,
        )
    else:
        draw.text((rx, stats_top + 188), "0", font=sf, fill=BLUE_LIGHT)
        iw = draw.textlength("0", font=sf)
        draw.text(
            (rx + iw + 10, stats_top + 210),
            "张",
            font=font(24, FONT_MEDIUM),
            fill=BLUE_MUTE,
        )
        draw.text(
            (rx + iw + 50, stats_top + 212),
            "（下次试试让我画图）",
            font=font(20, FONT_REGULAR),
            fill=BLUE_MUTE,
        )

    # Block 2: Topics flat white card (only rendered when topics exist, height adapts to 1/2/3)
    if n_topics > 0:
        draw.rounded_rectangle(
            (M, topics_top, W - M, topics_bot), radius=28, fill=WHITE
        )
        section_title = "相遇的话题" if n_topics == 1 else "最常召唤的话题"
        draw.text(
            (M + 44, topics_top + 38),
            section_title,
            font=font(26, FONT_SEMIBOLD),
            fill=BLUE_DARK,
        )

        max_cnt = max((t.count for t in topics), default=1)
        ry = topics_top + 106
        for idx, topic in enumerate(topics):
            if n_topics == 1:
                # Single topic: clean without redundant "1." prefix
                text_x = M + 44

            else:
                draw.text(
                    (M + 44, ry),
                    f"{idx + 1}.",
                    font=font(26, FONT_SEMIBOLD),
                    fill=BLUE_MAIN if idx == 0 else BLUE_LIGHT,
                )
                text_x = M + 86

            ct = f"{topic.count:,} 次"
            cf = fit(font, ct, 26, 340)
            ctw = draw.textlength(ct, font=cf)
            max_tw = int(W - M - 44 - ctw - 24 - text_x)
            tf = font(26, FONT_MEDIUM)
            clean_t = truncate_text(draw, topic.title, tf, max_tw)
            draw.text((text_x, ry), clean_t, font=tf, fill=BLUE_DARK)

            draw.text((W - M - 44 - ctw, ry), ct, font=cf, fill=BLUE_MAIN)

            bx0, bx1 = text_x, W - M - 44
            by0 = ry + 48
            draw.rounded_rectangle((bx0, by0, bx1, by0 + 10), radius=5, fill=TRACK)
            bw = max(1, int((bx1 - bx0) * (topic.count / max_cnt)))
            draw.rounded_rectangle(
                (bx0, by0, bx0 + bw, by0 + 10),
                radius=min(5, bw // 2),
                fill=BAR_COLS[idx],
            )
            ry += 98

    # Adaptive closing copy based on summon volume
    if data.total_calls == 1:
        line1, line2 = "很高兴今年与你初次相遇，", "以后也欢迎随时在水源喊我。"
    elif data.total_calls <= 5:
        line1, line2 = "虽然今年只聊过短短几次，", "来年也欢迎随时来找小狼玩。"
    else:
        line1, line2 = "这一年承蒙关照，", "来年也随时在水源喊我。"

    draw.text(
        (M + 12, footer_anchor), line1, font=font(30, FONT_MEDIUM), fill=BLUE_DARK
    )
    draw.text(
        (M + 12, footer_anchor + 46), line2, font=font(30, FONT_MEDIUM), fill=BLUE_MAIN
    )

    first, last = dotted(data.first_at), dotted(data.last_at)
    if first and last and first != last:
        date_line = f"统计区间：{first} — {last}"
    elif first:
        date_line = f"互动日期：{first}"
    else:
        date_line = f"统计截至：{dotted(data.as_of)}"

    draw.text((M + 12, H - 150), date_line, font=font(21, FONT_REGULAR), fill=BLUE_MUTE)
    draw.text(
        (M + 12, H - 114),
        "AI小狼 · 水源社区",
        font=font(21, FONT_REGULAR),
        fill=BLUE_MUTE,
    )

    paste_sticker_clean(
        img,
        sticker,
        target_box=(268, 268),
        anchor_br=(W - 56, H - 50),
    )

    img.convert("RGB").save(out_path, format="PNG", optimize=True)


def dotted(stamp: str | None) -> str:
    return stamp[:10].replace("-", ".") if stamp else ""


def fit(
    font, text: str, size: int, width: int, bold: bool = True
) -> ImageFont.FreeTypeFont:
    face = font(size, bold)
    while face.getlength(text) > width and size > 8:
        size -= 1
        face = font(size, bold)
    return face


class PillowAnnualRecapRenderer:
    def __init__(
        self,
        bot: str = "wolf_lumine",
        trigger: str = "【小狼】",
        *,
        font_loader: Callable = load_font,
        choose: Callable = random.choice,
    ) -> None:
        self.font = font_loader
        self.choose = choose
        self.bot = bot
        self.trigger = trigger

    def render(self, recap: AnnualRecap) -> bytes:
        output = BytesIO()
        render_style_e(
            recap,
            emoji(self.choose(emoji_names())),
            output,
            self.font,
            self.bot,
            self.trigger,
        )
        return output.getvalue()
