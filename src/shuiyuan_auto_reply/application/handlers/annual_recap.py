from .callback import CallbackMessageHandler


class AnnualRecapHandler(CallbackMessageHandler):
    def __init__(self, predicate, callback, priority: int = 35) -> None:
        super().__init__(
            name="annual_recap",
            priority=priority,
            predicate=predicate,
            callback=callback,
        )
