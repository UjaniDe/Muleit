# Can we stop scam money before anyone complains?

**Yes by our rule, but not convincing, because payment size alone did as well in rupees.**

This part is closed. The full version won't be built.

Run once: [`early-quick-answer-20261227T070104Z-9af33a3`](../../runs/early-quick-answer-20261227T070104Z-9af33a3.json). 900 new practice cases in an invented world. The [plan](../early-action-plan.md) was committed first.
This is the generous quick version: every check is right and takes an hour, and criminals don't react.

| | Best rule (quick exit) | Trained model | Gap, with 95% interval |
|---|---|---|---|
| **Stolen money stopped, average case** | 9.3% | **37.8%** | **+28.5 points (26.0 to 31.1)** |
| Of all stolen rupees | 28.0% | 93.6% | +65.6 |
| Harm, hours waited per 1,000 innocent payments (budget 5) | 4.96 | 4.96 | |
| Left out: fan-out | 5.7% | 34.0% | +28.3 (24.3 to 32.4) |
| Left out: chain | 19.4% | 37.3% | +17.9 (14.0 to 21.8) |
| Left out: many small amounts | 2.7% | 42.1% | +39.4 (34.7 to 44.3) |

## Why this is not as good as it looks

**1. Amount alone beats all our simple rules.** The shortcut test trained trees on nothing but the payment's size:

| | Best rule | Amount alone | Full model |
|---|---|---|---|
| Stolen money stopped, average case | 9.3% | 24.8% | 37.8% |
| Of all stolen rupees | 28.0% | **94.4%** | 93.6% |

- "Stop the largest payments" is a simple rule, and we didn't include it. Its nearest relative, RBI's ₹10,000 idea, was dropped from the plan to keep it to two pages. That was Claude's mistake.
- Against amount alone, the model leads by 13.0 points in the average case, not 28.5. That is still above 5, but the run didn't save what an interval needs, so we can't give one.
- **In rupees the model adds nothing** over amount alone.
- The shortcut alarm didn't sound, because it was set to go off within 5 points of the full model. It should have compared the shortcut with the best rule too.

**2. Our world probably makes size too easy.** Innocent large transfers have the same amounts as scams, but there are few of them. The budget allows about 13 stops a case, so a player can stop nearly every large payment and stay inside it.
How common such transfers are is a guess of ours. It isn't changed now, because we have seen the result.

**3. Most alerts would be wrong.** Scams are far more common in our simulator than in real life.

| Of the payments stopped, how many were right | Best rule | Model |
|---|---|---|
| In our simulator, where scams are far too common | 6.4% | 21.5% |
| At 1 scam in 100,000 payments, **a guess** | 0.2% | **0.7%** |

At the guessed rate, the model stops about 500 innocent payments for every scam, to make about 3 right alerts.

## The overlap check, run first

[`early-overlap-20261227T065350Z-f90f198`](../../runs/early-overlap-20261227T065350Z-f90f198.json), 300 training cases. How often at least half of what arrived left again within an hour, for arrivals of ₹500 or more:

| Accounts | Passed on within an hour |
|---|---|
| Innocent people, all | 5.4% |
| Innocent quick movers | 14.7% |
| Innocent shops | 12.7% |
| Mules, with stolen money | 29.9% |

They overlap: 97% of all quick exits are by innocent accounts. The numbers weren't changed afterwards.
