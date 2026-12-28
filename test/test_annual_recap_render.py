from dataclasses import replace
from datetime import date
from io import BytesIO
from unittest.mock import Mock, patch

import pytest
from PIL import Image, ImageFont

from shuiyuan_auto_reply.application.annual_recap import aggregate
from shuiyuan_auto_reply.domain import ActorRef, Channel
from shuiyuan_auto_reply.domain.annual_recap import AnnualInteraction
from shuiyuan_auto_reply.infrastructure.rendering.annual_recap import (
    PillowAnnualRecapRenderer,
)
from shuiyuan_auto_reply.infrastructure.rendering.annual_recap_assets import (
    emoji_names,
    font_face,
)


@pytest.mark.parametrize(
    "n,height", [(0, 960), (1, 1146), (2, 1244), (3, 1340), (-1, 900)]
)
def test_cards(n, height):
    actor = ActorRef(
        Channel.FORUM, "1", "x" * 300, "非常长的名字" * 60 if n > 0 else None
    )
    rows = tuple(
        AnnualInteraction(
            i, k, "非常长的标题abc" * 120, f"2026-05-0{i+1}T00:00:00+00:00", 10**16, 0
        )
        for i, k in enumerate(
            {0: [], 1: [1], 2: [1, 2, 1], 3: [1, 1, 1, 2, 2, 3], -1: [0]}[n]
        )
    )
    recap = aggregate(2026, actor, rows, date(2026, 12, 28))
    if n == 3:
        recap = replace(
            recap,
            total_calls=10**12,
            image_count=10**17,
            display_name=actor.username.upper(),
        )
    for name in emoji_names()[n + 1 :: 5]:
        renderer = PillowAnnualRecapRenderer(
            font_loader=lambda size, bold: ImageFont.load_default(size=size),
            choose=lambda names: name,
        )
        with Image.open(BytesIO(renderer.render(recap))) as card:
            assert card.size == (1040, height)
            assert card.getpixel((0, 0)) == (240, 247, 255)
            assert card.getpixel((100, 230)) == (255, 255, 255)
            assert card.crop((984, 0, 1040, height)).getcolors() == [
                (56 * height, (240, 247, 255))
            ]
            assert (
                len(card.crop((730, height - 280, 984, height - 50)).getcolors(100000))
                > 100
            )
            if n == 2:
                assert card.getpixel((530, 777)) == (104, 170, 245)
                assert card.getpixel((552, 777)) == (234, 244, 255)


def test_font_detection(monkeypatch):
    for name in ("INDEX", "REGULAR", "BOLD"):
        monkeypatch.delenv("SHUIYUAN_ANNUAL_FONT_" + name, raising=False)
    font_face.cache_clear()

    def fake(path, size, index):
        font = Mock()
        font.getname.return_value = (
            "Noto Sans CJK SC" if index == 4 else "Noto Sans CJK JP",
            "Bold",
        )
        return font

    with patch.object(ImageFont, "truetype", fake):
        assert font_face(True)[1] == 4
        with pytest.raises(RuntimeError, match="Noto Sans CJK SC"):
            font_face(False)
    font_face.cache_clear()


def test_excluded_emojis():
    names = set(emoji_names())
    assert len(names) == 14
    assert names.isdisjoint(
        {
            "sheet2_11.png",
            "sheet2_18.png",
            "sheet2_20.png",
            "sheet2_21.png",
            "sheet2_22.png",
            "sheet2_23.png",
        }
    )
