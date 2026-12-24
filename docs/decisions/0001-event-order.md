# 0001: Event order

**Decision.** Events run by time, then phase, then event ID.

| Phase | Events |
|---|---|
| Settlement | deposit, settled transfer, failed transfer |
| Hold | place hold, release hold |
| Transfer | new transfer, withdrawal |

- **Time** is a whole number of microseconds. Floats can round two instants to the same value.
- **Deposits** count as settlements, because SPEC section 3 doesn't place them. A hold at the same
  instant can therefore reach the money.
- **Event IDs** compare as text, so `e10` comes before `e9`. This only breaks ties the same way
  every time; it has no other meaning.
- **Repeats:** the same event is ignored. The same ID with different details is an error.

**Late events.** `replay` rebuilds the ledger from all known events. The live queue refuses an event
that should have come before one it already handed out. One result: a payment can't settle in the
same microsecond it starts, so simulated delays must be at least one microsecond.

**Rejected: undoing and redoing events in place.** It would be faster for a single late event, but
every ledger operation would need a correct reverse. Revisit if replay is measured to be too slow.
