# 0003: Snapshots, split and scoring

**Snapshots.** Every account is judged on the same date, using the 180 days before it. The answer is
whether it was flagged in the next six months.

For the test date, the history stops a week early, on 23 June 2025, because later payments are
incomplete. See the [final test plan](../final-test-plan.md).

Rejected: cutting each mule's history at its own flag date. Other accounts have no such date, so a
model could learn how the cutoff was chosen.

**Split.** 60% training, 15% validation, 25% test. No account is in two sets. Accounts that share
more counterparties than chance explains are kept together as a possible ring. The threshold comes
from comparing the data with a shuffled copy, without using labels.

**Late-flagged mules** were flagged only after the six-month window. Two results are always reported:

| Result | Late-flagged mules | Use |
|---|---|---|
| Strict | Kept; an alert on one is a false alarm | Headline, and every model choice |
| Left out | Removed | Reported beside it |

**Early catches.** Reports also give the number of late-flagged mules in the top 100 alerts, and how
many days before their flag date that was. It is **never** used to choose or tune a model: by then we
would be choosing on answers a bank could not have had.

**Mule rates differ between the sets**, so they are saved with the lock. Results are reported as an
improvement over each set's own rate, with a 95% interval.

**Test lock.** `preview` shows the split and locks nothing. `lock` accepts only a split that matches
an approved preview. The hash covers the late-flagged accounts and their dates. Every use is logged.
