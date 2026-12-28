import re
from collections import Counter
from datetime import UTC, date, datetime
from zoneinfo import ZoneInfo

from shuiyuan_auto_reply.domain import ActorRef, ConversationRef
from shuiyuan_auto_reply.domain.annual_recap import (
    AnnualInteraction,
    AnnualRecap,
    AnnualTopic,
)

from .ports.annual_recap import AnnualInteractionRepository

SHANGHAI = ZoneInfo("Asia/Shanghai")


def positive_id(value: object) -> int | None:
    if re.fullmatch(r"[0-9]{1,19}", str(value)) and 0 < int(str(value)) < 2**63:
        return int(str(value))
    return None


def midnight(day: date) -> str:
    return (
        datetime.combine(day, datetime.min.time(), SHANGHAI).astimezone(UTC).isoformat()
    )


def year_bounds(year: int) -> tuple[str, str]:
    return midnight(date(year, 1, 1)), midnight(date(year + 1, 1, 1))


def measure_assistant_reply(text: str) -> tuple[int, int]:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(
        r"<div\b[^>]*\bdata-signature\b[^>]*>.*?</div>|<!--.*?-->",
        "",
        text,
        flags=re.S | re.I,
    )
    # Keep code examples in the character count but skip their image syntax.
    count = 0

    def clean(match: re.Match) -> str:
        nonlocal count
        if match["image"]:
            count += 1
            return ""
        return match[0]

    text = _MARKDOWN.sub(clean, text)
    return len("".join(text.split())), count


_MARKDOWN = re.compile(
    r"^ {0,3}(?P<fence>`{3,}|~{3,})[^\n]*\n.*?(?:^ {0,3}(?P=fence)[ \t]*$|\Z)"
    r"|(?P<ticks>`+).*?(?P=ticks)|\\."
    r"|(?P<image>!\[[^\]\n]*\]\(\s*upload://[\w.-]+\s*\))",
    re.M | re.S,
)


def aggregate(
    year: int, actor: ActorRef, rows: tuple[AnnualInteraction, ...], today: date
) -> AnnualRecap:
    hours = Counter()
    days = set()
    counts = Counter()
    latest = {}
    titles = {}
    times = []
    for row in rows:
        stamp = datetime.fromisoformat(row.occurred_at).astimezone(SHANGHAI)
        times.append(stamp)
        hours[stamp.hour] += 1
        days.add(stamp.date())
        key = row.topic_id
        if key > 0:
            counts[key] += 1
            if key not in latest or stamp >= latest[key]:
                latest[key] = stamp
                title = re.sub(r"(?<!\d):[A-Za-z0-9_+-]+:", "", row.topic_title)
                titles[key] = " ".join(title.split()) or f"话题 #{key}"
    ids = sorted(counts, key=lambda k: (-counts[k], -latest[k].timestamp(), k))[:3]
    return AnnualRecap(
        year,
        actor.username,
        actor.display_name,
        len(rows),
        sum(r.reply_chars for r in rows),
        sum(r.image_count for r in rows),
        len(days),
        min(times).isoformat() if times else None,
        max(times).isoformat() if times else None,
        max(range(24), key=lambda h: hours[h]) if times else None,
        (
            max(range(24), key=lambda h: (hours[h] + hours[(h + 1) % 24], hours[h]))
            if times
            else None
        ),
        tuple(AnnualTopic(k, titles[k], counts[k]) for k in ids),
        min(today, date(year, 12, 31)).isoformat(),
    )


class AnnualRecapService:
    def __init__(self, repository: AnnualInteractionRepository) -> None:
        self.repository = repository

    async def summarize(
        self, year: int, actor: ActorRef, conversation: ConversationRef, today: date
    ) -> AnnualRecap:
        start, end = year_bounds(year)
        rows = await self.repository.list_interactions(
            bot_id=conversation.bot_id,
            persona_id=conversation.persona_id,
            acting_user_id=positive_id(actor.external_id),
            acting_username=actor.username,
            start_utc=start,
            end_utc=end,
        )
        return aggregate(year, actor, rows, today)
