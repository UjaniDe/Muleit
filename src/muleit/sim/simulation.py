"""Runs one case: takes events in order, applies them to the ledger, and keeps what happened."""

from muleit.ledger import Ledger, LedgerError
from muleit.sim.events import Event, EventQueue, SettleTransfer
from muleit.sim.payments import Payment
from muleit.sim.world import World


class Simulation:
    def __init__(self, world: World) -> None:
        self.now = 0
        self.banks = {account.name: account.bank for account in world.accounts}
        self.ledger = Ledger()
        for account in world.accounts:
            self.ledger.open_account(account.name, account.opening)
        self.done: list[Event] = []
        """What the ledger accepted, in order."""
        self.refused: list[Event] = []
        self._queue = EventQueue()

    def schedule(self, event: Event) -> None:
        self._queue.push(event)

    def run_until(self, time: int) -> None:
        """Apply everything up to and including `time`."""
        self.now = max(self.now, time)
        while self._queue.next_time is not None and self._queue.next_time <= time:
            event = self._queue.pop()
            try:
                event.apply(self.ledger)
            except LedgerError:
                self.refused.append(event)
                continue
            self.done.append(event)
            if isinstance(event, Payment):
                # Only a payment that was really made can arrive.
                self.schedule(
                    SettleTransfer(event.arrives, f"{event.event_id}-arrives", event.transfer_id)
                )
