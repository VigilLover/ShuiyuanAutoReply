from datetime import date

from shuiyuan_auto_reply.application.annual_recap import (
    aggregate,
    measure_assistant_reply,
    year_bounds,
)
from shuiyuan_auto_reply.domain import ActorRef, Channel
from shuiyuan_auto_reply.domain.annual_recap import AnnualInteraction


def test_measure():
    img = "![图|690x420](upload://abc.png)"
    assert measure_assistant_reply(
        f'你 好\r\n!{img}{img}<!--\n{img}--><div data-signature="a">{img}</div>'
    ) == (3, 2)
    for text in [
        f"`{img}`",
        f"```md\n{img}\n```",
        f"~~~\n{img}\n~~~",
        "\\" + img,
        "![x](https://x)",
    ]:
        assert measure_assistant_reply(text) == (len("".join(text.split())), 0)


def test_peak_and_rank():
    assert year_bounds(2026) == (
        "2025-12-31T16:00:00+00:00",
        "2026-12-31T16:00:00+00:00",
    )
    rows = tuple(
        AnnualInteraction(i, k, title, f"2026-03-01T{h}:00:00+00:00", 5, 2)
        for i, (k, title, h) in enumerate(
            [
                (4, "旧", 15),
                (4, "新 :abc:  23:00", 16),
                (3, "三", 15),
                (2, ":emoji:", 15),
                (1, "一", 14),
            ]
        )
    )
    recap = aggregate(2026, ActorRef(Channel.FORUM, "7", "x"), rows, date(2027, 2, 1))
    assert (
        recap.total_calls,
        recap.active_days,
        recap.reply_chars,
        recap.image_count,
    ) == (5, 2, 25, 10)
    assert recap.peak_hour == recap.peak_window == 23
    assert recap.as_of == "2026-12-31"
    assert [t.title for t in recap.topics] == ["新 23:00", "话题 #2", "三"]
