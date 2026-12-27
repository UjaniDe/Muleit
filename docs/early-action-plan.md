# Plan: acting before anyone complains

Status: **closed on 27 December 2026.** Only the quick answer was built. The full version won't be built. Section 9 was added at Ujani's request and committed before any result.

**Result:** "Yes by our rule, but not convincing, because payment size alone did as well in rupees." The model beat our best rule by 28.5 points, but the rules we chose were weak. See the [report](reports/early-quick-answer.md). The rest of this page is the plan as it was approved.

**The question.** Can the system stop scam payments before a complaint, without bothering too many innocent people? And does a trained model do it better than a simple rule? In M2, 315 of 500 cases were already over at the complaint (run `m2-case-speed-20261226T192922Z-55cde8c`).

## 1. The choices for each payment

| Choice | What happens |
|---|---|
| Let it through | Nothing |
| Delay it | It waits one hour, then goes unless someone objects |
| Ask a person | It waits until bank staff decide. Limited checks a day |

**A delay alone will save little.** On the complaint curve we use (Thai data), only 2% of victims complain within an hour, and 17% within three. A delay mainly buys time for a person to look.

## 2. What RBI allows

Read on RBI's site, 27 December 2026 [1]. **Dates confirmed:** issued 27 November 2026, in force from 1 July 2027, or earlier if a bank chooses.

| RBI's text (paragraphs 5 and 68) | What it means here |
|---|---|
| A bank may hold a transaction's amount, or an account, on its own assessment | **No complaint is needed** |
| It needs a high degree of suspicion, and approval at a higher level | A score alone can't place a hold. A person must approve |
| The customer is told promptly, with reasons, and has 7 days to explain. The bank then has up to 7 days to decide | A wrong hold can last days, so our simulated harm is too low. A mule also learns of it |

**Not covered: a short automatic delay.** RBI's April paper suggested a one-hour lag above ₹10,000 [2], but I found none in its later draft for commercial banks [3]. So automatic delays stay **inside the simulator**, and the product only recommends. A bank or lawyer must confirm this reading.

## 3. What the system can see

- **One bank's view:** payments in and out of its own accounts, their balances, and imperfect mule scores for them (AUC 0.87, and 0.68 beside it). This is the main version, because the payer's bank decides. M2's view of all 5 banks is shown beside it.
- **Never:** who is a mule, which money is stolen, the tactic, or the future. A test will enforce it.

## 4. The simple rules

1. **High score:** stop payments from accounts above a mule score.
2. **Quick exit:** stop a payment if most of the money that just arrived is leaving within a set time, above a minimum amount.
3. **Both together.**

**Harm** is the hours innocent payments wait, per 1,000 innocent payments. **Budget: 5** (`ASSUMPTION`). People affected and rupee-hours are shown beside it. **Every rule may mix two settings** by a seeded coin flip, so it can use the whole budget. The mix is set on practice cases, then frozen.

## 5. The trained model

Boosted trees (XGBoost, already installed), with the same information and as many tuning tries as the best rule. Inputs: amount, share of the balance leaving, time since money arrived, recent money in and out, new payee or not, and mule score.

**Final test:** 600 fresh cases, 120 for each of the five tactics, opened once. "Mix with a shop" and "wait, then move" stay out of all training and tuning. The score is the share of all stolen money saved, averaged over **every** case, with 5 training seeds.

**Suggested pass mark, all needed:** the model saves at least **5 points** more than the best rule, with the 95% interval above 0. It is also ahead on the two unseen tactics alone, and not behind in rupees. Both stay within the budget, with harm within 10% of each other; otherwise the result is "unclear", not a pass.

## 6. Stopping it learning our simulator's quirks

**Two quirks could hand over the answer today.** Innocent people never pay money on *because* it arrived, so a quick exit almost gives a mule away. And scams average about ₹81,900 against ₹1,260 for normal payments, so size alone may be enough.

- **Fix first, before any result:** add innocent people who pass money on quickly (rent collectors, event organisers, payday bills) and make large payments. This is edge case E16. Their numbers are `ASSUMPTION`s, fixed in advance.
- **Shortcut test:** train on amount alone, and on time of day alone. If either comes close to the full model, we stop and look.
- **No giveaway inputs:** no account names, creation order, case day or payment ID.
- **Changed worlds:** without retraining, we halve and double the mule speed and the number of innocent quick movers.

None of this can show that it works at a real bank.

## 7. What we reuse, what is new, and time

**Reuse:** ledger, tracing, criminals, mule scores, saved runs, and the best M2 rule after a complaint. **New:** everything in the table.

| Stage | Work | Claude's time, tests and runs included |
|---|---|---|
| **Quick answer** | Innocent quick movers, one bank's view, rules, model. Replay cases and mark the payments each would stop, assuming every check is right and takes an hour. No rupee is counted twice | 2 to 3 hours |
| **Full version**, only after a yes | Real waiting, limited checks, staff who are sometimes wrong, criminals who react, then the final test | 4 to 6 hours |

Estimates; your review time is extra. **The quick answer stops after 3 days, finished or not.** It uses new practice cases and the three training tactics: train on two, test on the third, three ways round. **It is a yes only if both hold:**

- The best early player stops at least **10%** of all stolen money before the complaint, within the budget. Otherwise acting early isn't worth it.
- The model beats the best rule by at least 5 points. Otherwise the rule is enough. Section 9 says when the answer is "unclear".

Checks are never wrong here, which is generous. So a yes only means "worth building".

## 8. If this fails too

- Publish it as it is. No new settings, second model or easier pass mark. Only a bug shown by a failing test allows a rerun.
- **If early action works but the model doesn't,** the product uses the simple rule. **If neither works,** we say so.
- Either way, **I'd drop the learned hold policy (M3)** and move to the explanation checker (M4), which doesn't need this simulator. That changes SPEC, so it is your decision.

## 9. Fixed before any result

**Number of cases.** 900 for the answer, 300 for each training tactic. Another 300 each for training, and 300 each for choosing settings: 2,700 in all, from new seeds (50000 to 55999).
If the gap varies between cases by as much as 50 points, more than the 32 or so in M2, 900 cases give an interval of about 3.3 points each side. So a true gap of 5 could be told from 0.

**The answer**

| Answer | When |
|---|---|
| **No** | The best early player stops under 10% of stolen money, or the gap is under 5 points |
| **Unclear** | The gap is 5 or more, but its 95% interval includes 0, harm is off, or a shortcut comes close |
| **Yes** | Neither of the above |

- **Harm is off** if either player goes over 5.5 on the answer cases, or the two differ by more than 10%. Settings are frozen on other cases, so landing exactly on 5 can't be promised.
- **A shortcut comes close** if amount alone, or time of day alone, saves within 5 points of the full model.
- For each left-out tactic, the rules, the model and their mixes are all chosen on the other two. Each kind of rule, and the model, gets 36 settings. A mix counts as the average of its coin flip.
- Money counts only if stopped before the first complaint, out of all stolen money, averaged over all 900 cases. Rupees are shown beside it.
- Harm counts payments and cash withdrawals by innocent people and shops, for the 7 days from the day of the scam. A mule's own payments count for neither side.

**How many alerts are right.** Scams are far more common in our simulator than in real life, and every report of this number says so. Beside it goes an estimate for a rarer rate: **1 scam in 100,000 payments, a guess.**
It divides about 28 lakh fraud reports in 2025 by a year of UPI payments at November 2026's 24.72 billion a month. Many scams aren't reported and not all are paid by UPI, so it is rough.

**Innocent quick movers come first.** Before any rule or model runs, one saved run shows how often innocent and mule accounts pass on at least half of what arrived within an hour. Their numbers, all `ASSUMPTION`s in `settings.toml`, don't change after any rule or model result. The kinds:

- people who collect from a group and pay it on;
- people who pay bills when their salary arrives;
- one-off large transfers, with amounts from the **same** curve as scams, about half of which are passed on.

**Left for the full version:** the view of all 5 banks, the weaker mule scores, and the changed worlds. The quick answer is run once.

## Sources

1. RBI/2026-27/311, commercial banks: https://www.rbi.org.in/Scripts/NotificationUser.aspx?Id=13763&Mode=0 (the payments banks version, 316, has the same procedure)
2. RBI discussion paper, 9 April 2026: https://rbi.org.in/Scripts/PublicationsView.aspx?id=23810
3. RBI draft for commercial banks, undated on the page: https://www.rbi.org.in/scripts/bs_viewcontent.aspx?Id=5221
