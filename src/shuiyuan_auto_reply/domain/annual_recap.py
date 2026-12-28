from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class AnnualInteraction:
    post_id: int
    topic_id: int
    topic_title: str
    occurred_at: str
    reply_chars: int
    image_count: int


@dataclass(frozen=True, slots=True)
class AnnualTopic:
    topic_id: int
    title: str
    count: int


@dataclass(frozen=True, slots=True)
class AnnualRecap:
    year: int
    username: str
    display_name: str | None
    total_calls: int
    reply_chars: int
    image_count: int
    active_days: int
    first_at: str | None
    last_at: str | None
    peak_hour: int | None
    peak_window: int | None
    topics: tuple[AnnualTopic, ...]
    as_of: str
