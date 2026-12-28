from typing import Protocol

from shuiyuan_auto_reply.domain.annual_recap import AnnualInteraction, AnnualRecap


class AnnualInteractionRepository(Protocol):
    async def list_interactions(
        self,
        *,
        bot_id: str,
        persona_id: str,
        acting_user_id: int | None,
        acting_username: str,
        start_utc: str,
        end_utc: str,
    ) -> tuple[AnnualInteraction, ...]: ...


class AnnualRecapRenderer(Protocol):
    def render(self, recap: AnnualRecap) -> bytes: ...
