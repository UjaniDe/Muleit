# Plan: M2, the simulator

Status: **closed on 27 December 2026, before the locked test.** Steps 1 to 4 are built. Steps 5 and 6 were not done.

## How this ended

**This is a practice finding, not a final result.** The 500 test cases were never made or run, and stay unopened. The M2 gate has not been passed.

On 200 practice cases, the gap between the oracle and the best simple rule is below the 15-point pass mark however we count it:

| Version | Gap | Where it comes from |
|---|---|---|
| As built | **13.5 points** (interval 9.2 to 18.0) | Run [`m2-tune-20261226T214341Z-132cf32`](../runs/m2-tune-20261226T214341Z-132cf32.json) |
| With the oracle's bug fixed | **About 14.9 points** | Run [`m2-oracle-weakness-20261227T035601Z-8b86f4b`](../runs/m2-oracle-weakness-20261227T035601Z-8b86f4b.json), using a switch that is normally off |
| Bug fixed, and the rule using its full harm budget | **About 11.3 points** | **Arithmetic on those two runs, not a run.** Without the bug fix it is about 9.9 |

- **What it suggests:** in this invented world, simple rules leave little for a learned hold policy to add. The first interval reaches above 15, so this is not proof.
- **Known bug, not fixed, by decision:** the oracle ignores stolen money still on its way to a mule, and so does the hindsight player that checks it. So the oracle, and its 1.7-point check, are both weaker evidence than they look. The conclusion is the same either way. Details are in section 10, step 4.
- **Also not met:** the oracle loses to the best rule in rupees, 73.2% to 78.1%.
- **Next:** [acting before anyone complains](early-action-plan.md). Its [quick answer](reports/early-quick-answer.md) has been run.

The rest of this page is the plan as it stood. It was approved on 26 December 2026, with the changes written in below.

**The question.** When a scam is reported, how much stolen money could be saved, and how close do simple rules get
to the best possible? If simple rules are already close, there is little left for AI to add in M3.

`ASSUMPTION` marks a guess. Every result will be about an invented world, not a real bank.

## 1. The smallest useful simulator

One **case** is one scam: money leaves a victim, moves through criminals' accounts, and the victim complains. Each case
is its own small world, so hundreds can run separately.

| Part | Smallest version |
|---|---|
| Accounts | About 300: ordinary people, a few shops, and 5 to 40 mules |
| Length | 7 normal days first, then up to 72 hours after the complaint |
| Payments | Instant transfer, half-hourly batch transfer, cash withdrawal, crypto exit |
| Banks | 5, each with its own delay before a hold takes effect |
| Complaint | Arrives after a random delay. Some are wrong, repeated or false |

**Already built:** the ledger (balances, transfers, holds) and the event queue (order, repeats, late events).

**New:**

- **Tracing.** Works out how much of each balance is stolen, in the two ways SPEC asks for: proportional and first-in-first-out.
  A hold takes the stolen money first, and held money stays put. Otherwise, spending clean money later would seem to carry away stolen money the bank had already blocked.
- **The world.** Creates accounts and normal payments from a seed.
- **`Observation`.** The only thing a rule may see: reported payments, complaints and its own holds. Never who is a mule. A test enforces this.
- **Criminals, rules, oracle and scoring,** described below.

**Same world for everyone.** Each actor has its own random stream, so a hold can't change what an unrelated customer does.
Every rule faces exactly the same cases, which makes comparisons fair.

**Left out for now:** learned criminals, trained risk scores, festivals, customer notices, screens and any AI.

## 2. The scripted criminals

All five are in SPEC section 5. They work at the level already public, on invented accounts.

| Tactic | What it does | Real pattern it copies | Evidence |
|---|---|---|---|
| **Fan-out** | Splits the money across many mules at once, then each cashes out | A Madhya Pradesh case: 76 accounts, then 493, 12,720 and 7,218 | [1], and a case with 2 accounts feeding 26 in [2], box 12 |
| **Chain** | Passes it from mule to mule, taking a small cut each time | "Pass-through" transfers; a Hyderabad case had 13 layers | [2], paragraph 28; [3] |
| **Many small amounts** | Breaks it into payments of ₹500 to ₹5,000 | The same Hyderabad case: hundreds of accounts got that much each | [3]; "smurfing" in [2], paragraph 29 |
| **Mix with a shop** | Pays an innocent shop, and takes goods or cash back | Fraud money spent by QR code at shops, whose accounts police then trace; a petrol pump used to turn it into cash | [4], [5] |
| **Wait, then move** | Leaves the money for hours or days, then moves it quickly | **Weak evidence.** Sources describe *accounts* left quiet or aged first, not stolen *money* left waiting | [6], [7]. The waiting itself is `ASSUMPTION` |

- If a payment fails because of a hold, the criminal tries another mule. It never sees the holds themselves.
- **Two are kept back:** "mix with a shop" and "wait, then move" are never used to tune the rules. That shows how rules cope
  with something new. They also stay out of all training in M3, for Q3.

## 3. The simple rules

| Rule | What it does | What can be adjusted |
|---|---|---|
| **1. Do nothing** | The floor | Nothing |
| **2. First account** | Holds money only in the account the victim paid | Share of the reported amount: 25, 50, 75 or 100% |
| **3. Follow the money** | Traces it and holds the traced amount at every step | Skip accounts where the stolen share is under 0, 10, 25 or 50%, or the amount is under ₹0, ₹500 or ₹5,000 |
| **4. Follow the money, with mule scores** | The same, but only in accounts that look enough like a mule | How suspicious an account must be: the level that wrongly flags 50, 20, 5 or 1% of ordinary people. The same three amounts |
| **Freeze everything** | Blocks every traced account completely | Comparison only. It can't be the "best rule", because SPEC forbids holding more than the traced amount |

Every player, including the oracle, gets the same limit of 10 hold requests a case (`ASSUMPTION`) and the same bank delays.

**How the rules work in detail,** settled on 27 December 2026 before any rule was run:

- A rule may act whenever something new reaches the desk: a complaint, a reported payment or a bank's answer. If it wants more holds than it has requests left, the largest amounts go first.
- **Matching a complaint to a payment:** account and amount both right; otherwise the right account and the closest amount; otherwise the same amount to anyone. If nothing fits, nothing is held.
- **Rules are told every account's opening balance** in the main comparison (changed on 27 December, see section 11). With the reported payments, that gives any later balance.
  **This is generous:** it means one desk seeing balances at all 5 banks. A real bank sees only its own customers'.
- **The hidden-balances version is reported beside it.** There a rule works balances out: if an account pays out more than was seen arriving, the rest must have been there already.
- It never asks twice for the same money. If the bank found less than was asked for, it waits until the reports have caught up.
- **"Freeze everything"** asks for all the money in each traced account at that moment. Money that arrives later isn't blocked unless some of it is stolen.
- Each bank's delay is drawn once per case, evenly between 30 minutes and 6 hours.

### Where rule 4's imperfect scores come from

No model is trained. Each account gets one made-up score per case, and mules score higher on average. How much higher is set by an **AUC**: the chance that
a random mule scores above a random ordinary person. 0.5 is a coin toss and 1.0 is perfect.

| Setting | Value | Source |
|---|---|---|
| Score quality, main result | AUC 0.87 | M1's recommended model, logistic regression, outside `part_0396`. Run `final-test-20261224T141204Z-654c9b1` |
| Weaker version, reported beside it | AUC 0.68 | The same model and run, on all accounts |
| Using M1's figures here at all | | `ASSUMPTION`. That data is described as synthetic, and is not our invented world |
| Shape of the errors | Two bell curves of equal width | `ASSUMPTION` |
| Shops look partly like mules | Their average is halfway between people and mules | `ASSUMPTION`. Shops are busy, as mules are |
| Errors are separate for each account | | `ASSUMPTION`. Real mistakes probably come in groups, which would make this rule worse |

- **Why 0.87 is the main one:** a better score makes this rule stronger and the pass mark harder. A weak one would flatter the oracle.
- The rule sees only the score, never the truth. Only the score's quality is borrowed from M1, not its weights or data.

### Tuning on one set, judging on another

1. **Practice set:** 200 scored cases, using fan-out, chain and small amounts equally. Section 5 says which cases are scored. Every setting of every rule is tried on the same cases.
2. For each rule, the setting that saves most within the harm budget is frozen. The rule that saves most is named the **best rule**.
3. **Fresh set:** 500 new scored cases, never used before. The frozen rules and the oracle all play them, once.

The oracle has nothing to tune. If another rule does better than the chosen one on the fresh cases, we say so, and whether the oracle would still pass against it.

## 4. The oracle

The oracle plays the same game with the answers in front of it.

| | Rules | Oracle |
|---|---|---|
| Who is a mule | No; rule 4 has an imperfect score | **Yes** |
| Stolen amount in each account | Estimate, from balances and reported payments | **Exact** |
| Reporting delay | Yes | **None** |
| How fast mules usually move money | No | **Yes, on average** |
| Bank delay before a hold works | Yes | Yes |
| Can act before the complaint | No | No |
| Knows what will happen next | No | No |

### How it decides

Each time money moves, it does this:

1. List every mule account that has stolen money now.
2. For each, work out: **stolen amount × the chance it is still there when the bank acts.** The chance comes from the simulator's usual timings.
3. Ask for a hold on the highest one, for the exact stolen amount.
4. If no mule account is worth holding, look at innocent accounts holding stolen money, such as shops. Hold as many as are worth it, largest first, while the harm budget allows.
5. Keep requests back only when all 10 could still be needed. Otherwise there is no reason to wait.

*Example:* account A has ₹50,000 and usually empties in 10 minutes. B has ₹20,000 and usually empties in a day. If the bank takes an hour, B is the better choice.

**In detail,** settled on 27 December 2026 before the oracle was run on any case that counts:

- **Step 2:** the chance uses how long the money has already been in the account. Money that has sat for a day is less likely to leave in the next hour than money that just arrived.
- **Step 4, the budget:** the same as the rules', measured the same way: average harm per case. The oracle plays the cases one tactic at a time in turn, and its average so far may not pass 0.10 after any case.
  Room that one case doesn't use is there for the next. Nothing here is tuned. (Changed on 27 December, see section 11.)
- **Step 4, no gain from waiting:** before a hold, innocent money is priced as if held for all 72 hours, whenever it is asked for. Otherwise the oracle could wait until the last hour, when holding
  anyone's money costs almost nothing. No real bank could do that.
- **Step 5:** before each request, it works out what its last request would save if kept. That is the best of the other places the money is now, and the places it may go if a hold comes too late. It asks only if the hold is worth at least that much.
- It never asks for more than the stolen money in the account at that moment, and never before the victim complains.

### Why that is close to the best possible

- **It makes no wrong guesses.** It knows where the money is and who the mules are.
- **Holding a mule's money costs no harm,** so it never has to trade money saved against harm there.
- **What remains is luck and order:** it can't know exactly when a mule will move, and it picks one hold at a time.

**We check this instead of assuming it.** On 100 tiny practice cases, with at most 5 mules and 2 holds, the computer tries every possible choice with hindsight.
That gives the true best. The oracle passes if it is within 5 points of it on average (`ASSUMPTION`).

- If it isn't, we improve the oracle before opening the fresh cases.
- **How the best is found:** every mule account at every moment that could make a difference, for both holds, about 1,000 to 2,000 combinations a case. Asking for more than the stolen money there isn't allowed.
- **Innocent accounts** would take about half an hour a case to try fully. Instead, each hold the hindsight player hasn't used counts as saving the most stolen money an innocent account ever had, with no harm. That is generous, so it can only make the check harder to pass.
- The hindsight player knows the future, so nobody could match it fully. Tiny cases don't prove the same for big ones.
- If a rule beats the oracle at equal harm, the oracle has a flaw, and the result isn't trusted.

## 5. Measuring money saved and harm

**Money saved** = stolen money held at the end ÷ stolen money still in the system when the complaint arrived.

*Example:* ₹1,00,000 is stolen and ₹60,000 is left when the victim complains. Holding ₹30,000 saves 50%.

- The headline averages the scored cases equally. Otherwise a few huge scams would decide it. The rupee total is reported too.

### Which cases are scored

**A case is scored only if the criminal still has stolen money to move when the victim first complains.** Otherwise it is **too late**: only mules' cuts, scraps
or money already at shops are left. Without this, a case with a few hundred rupees of scraps would count as much as one with ₹50,000 still moving.

- **Decided before anyone acts.** Each case is first run up to the victim's first complaint with no player in it. So the answer is the same for every rule and the oracle.
- **Any amount counts,** even a small one. Money on its way to a mule counts too.
- **100 scored cases for each tactic.** Seeds are tried in order until there are 100, and every seed tried is kept and reported. The same rule picks the practice cases.
- **Expected number of cases:** about 1,470 for the fresh set. At the shares in section 10: 278 for fan-out, 455 for chain, 323 for small amounts, 217 for the shop
  and 200 for waiting. Those shares come from 100 cases each, so anything from about 1,300 to 1,750 is likely. The practice set needs about 700.
- **One exception, found on the practice cases:** first-in-first-out can say nothing stolen is left, because a mule's own spending used it up. Such a case is left out of that method's average and counted. It happened in 1 of 200, and not with proportional tracing, which decides the result.
- Money saved is still divided by *all* the stolen money left in the system, including cuts and money at shops.

**How the headline is worded:** "when there was still something to save, the oracle saved X points more than the best rule". The too-late share is always
beside it, overall and for each tactic. The overall share depends on running tactics until each has 100 scored cases, so the shares for each tactic matter more.

**Also reported, deciding nothing:** the share of *all* stolen money saved, across every case including the too-late ones. This is money held at the end ÷ money stolen,
added up in rupees, so large scams weigh more. Every rule and the oracle therefore also play the too-late cases.

### Harm

**Harm is reported as money, people and time,** because blocking ₹500 may hurt a poor person badly. These sit beside money saved in the main table, for every rule and the oracle:

| Measure | What it shows |
|---|---|
| **Rupee-hours** | Innocent people's money held × hours held. ₹1,000 for 24 hours is 24,000. Only this one is in the harm budget |
| **Innocent people held** | How many per 100 cases, split into ordinary people and shops |
| **How long** | Hours held for each of them: the middle value, the longest, and how many were held for over 24 hours |
| **Amount** | The middle amount held, and what share of the person's balance it was |

A rule can pass the budget and still hold many people for small amounts. If so, we say it next to the headline.

Shops that took stolen money in good faith count as innocent. Holding a mule's money is not counted as harm, even though some mules
are tricked into it. False complaints count towards harm.

**The harm budget.** To compare fairly, rupee-hours are divided by the stolen money still in the system × 24 hours. The budget is **0.10**
(`ASSUMPTION`, approved before any result). That is like blocking innocent money worth a tenth of the stolen amount for one day. Results at 0.02 and 0.50 are shown too, but decide nothing.
The budget is checked on the scored cases, the same ones as the headline. Harm in the too-late cases is reported beside it.

**How harm is added up:** each case gets its own ratio, and the budget is checked on the average over the scored cases. Money saved is averaged the same way, so both count every case equally.
The rupee version is reported beside it: all rupee-hours added up, then divided by all stolen money left × 24 hours. (Changed on 27 December, see section 11.) One very small case can still weigh heavily in the average.
All money held in an innocent account counts as harm, including the stolen part a shop received in good faith.

## 6. The pass mark

SPEC says: **the oracle must beat the best rule by 15 or more points at equal harm.**

In plain words: both may cause at most the same harm. If the best rule saves 40% of the money, the oracle must save at least 55%. That gap is the
room a learned policy could fill. With no gap, there is nothing worth learning.

**How it is decided**

- 500 fresh, locked, scored cases, 100 for each tactic, opened once, plus the too-late ones found on the way. Their settings, seeds and code are fixed and hashed first.
- The deciding number is the average gap over the 500 scored cases, at the 0.10 budget, with proportional tracing.
- It passes at 15 points or more. The 95% interval comes from resampling whole cases. If it dips below 15, we say the pass is uncertain.
- If the best rule goes over the budget on the fresh cases, it had an unfair advantage. The gap is still counted, and we say so.
- First-in-first-out tracing, the weaker mule scores and each tactic are reported beside it. If the conclusion changes, we say so first.

**The budget matters a lot.** With almost no harm allowed, rules can hardly act, so the oracle wins easily. That is why the budget was approved
before any result.

**It could fail.** "Follow the money" sees nearly every payment, and may already be close to the oracle. Good mule scores bring it closer.

| If it fails because | It means | What we do |
|---|---|---|
| Both save little | The money is gone before anyone can act | Report that speed matters more than AI |
| Both save a lot | Tracing is enough in this world | Report that the simple rule is good enough |
| The simulator has a bug | The result means nothing | Fix it, with a failing test first |

### If it fails

**Nothing is ever changed "so that it passes".** Only two things allow a change:

1. **A bug,** shown by a failing test. It is fixed even if that makes the gap smaller.
2. **A better source** for a number, named in the plan before the new run. A different guess is not a source.

- Each change is committed with its reason before the next round. That round uses 500 new scored cases, and the rules are tuned again.
- **Every round is reported,** in one table with the first round first: what changed, why, the bug or source, the gap with its interval, and the run ID.
- A later pass never replaces an earlier fail. The headline says "passed on round 2, after failing round 1".
- After two failed rounds we stop, publish both and rethink M3. SPEC says to fix the simulator before any learning, so M3 would need your decision.

## 7. Where each number comes from

| Number | Value | Source |
|---|---|---|
| Average scam size | About ₹81,900: ₹22,931 crore over 28 lakh reports in 2025 | RBI [8] |
| Spread of scam sizes | 45% are above ₹10,000, holding 98.5% of the value; about 92% of value is above ₹50,000 | RBI [8] |
| Curve for scam sizes | Log-normal, middle value about ₹7,600 | **Our fit.** Set from the average and the 45%. It then gives 98.0% and 90.6% for the other two, close to RBI's |
| Instant transfer limit | ₹1 lakh a day by UPI; ₹5 lakh a payment by IMPS | Google Pay [9]; NPCI [10], seen only in search results |
| Batch transfer | Every half hour, then credit within 2 hours | RBI [11] |
| Size of normal payments | About ₹1,260 on average | UPI, November 2026: ₹31.13 lakh crore over 24.72 billion payments [12] |
| Small-amount payments | ₹500 to ₹5,000 | One police case [3] |
| Number of layers and mules | 2 to 5 layers, 5 to 40 mules | `ASSUMPTION`. Real cases were far bigger [1], [3] |
| Cash limit | ₹20,000 a day for each account | `ASSUMPTION`. Search results disagree between ₹20,000 and ₹40,000 for one SBI card |
| Time before a mule moves money | 28% gone in 15 minutes, 53% in an hour; middle value 51 minutes | RUSI, UK data [14]. **Not Indian.** Replaced a guess of 10 minutes |
| The same, Thailand's speed | Middle value 2 minutes | [15]. **Not Indian.** A separate check, reported beside the main result |
| Time until the complaint | 17% within 3 hours, 49% within 30 hours, 81% within two weeks | Thai data [15]. **Not Indian.** Replaced a guess of 6 hours |
| Bank delay before a hold works | 30 minutes to 6 hours, by bank | `ASSUMPTION`. No official figure found |
| Reporting delay, mule's cut, false complaints, payments a day | Set in the config file | `ASSUMPTION` |
| Quality of the mule scores | AUC 0.87, and 0.68 beside it | M1's run, applied here as an `ASSUMPTION`. See section 3 |
| Harm budget, hold limit | 0.10; 10 requests | `ASSUMPTION`. Choices, not facts |

**The timing numbers matter most.** Two now have sources, but not Indian ones; [decision 0006](decisions/0006-timing-sources.md) says how they were fitted, and they won't change again without a better source. So after the test, four are halved and doubled, one at a time: time to move money, time to complain, bank delay and reporting delay.
That is reported, but can't change the pass or fail.

**One rough check against reality.** Government figures suggest about 20% of reported losses were saved: ₹11,158 crore saved by June 2026 [13], against ₹56,085
crore reported lost in 2021-2025 [8]. The periods differ, so it is rough. If our simple rules save far more or less of *all* stolen money, we explain why. We don't tune to match it.

## 8. What could make the results unrealistic

- **The guessed delays decide who wins the race.** This is the biggest risk.
- **We write both sides.** Our criminals may be easier, or harder, than real ones.
- **The rules see too much.** One desk seeing payments across all 5 banks is generous. A single small bank sees far less.
- **"Which rupee is stolen" is a choice.** The oracle and the score use the same tracing method, so both methods are reported.
- **Small worlds.** 300 accounts and 40 mules, against thousands in real cases.
- **The mule scores are too neat.** Their errors are random and separate. Real models make the same mistake on similar people.
- **Harm stops at 72 hours.** Real holds can last weeks, so real harm is larger.
- **Real evidence is one-sided.** Police cases are the ones that were caught.
- **Normal customers are too tidy.** Real people have odd months, joint accounts and shared phones.

## 9. Time, memory and disk

A quick timing on this Mac, not saved as a run: the ledger and queue handle 10,000 payment events in about 0.02 seconds. The rest are estimates, to be
measured after step 3.

| | Estimate |
|---|---|
| One case | 0.1 to 0.6 seconds. SPEC's target of 1,000 cases in 10 minutes means 0.6 |
| Finding the cases: about 2,200 runs with no player | 4 to 20 minutes on one core |
| Main runs: about 30,000, with both tracing methods. 12,400 for tuning, the rest on all 1,470 fresh cases | 50 minutes to 5 hours |
| Thailand's speed, on the same 1,470 cases: about 8,800 runs | 15 to 90 minutes |
| Checks after the test: 4 timing guesses halved and doubled, and the weaker mule scores. About 25,000 runs, as they also use all 1,470 cases | 40 minutes to 4 hours |
| Trying every choice on 100 tiny cases | **Measured:** 4 minutes with 5 programs at once |
| Main runs on the 1,470 fresh cases, about 17,600 | **Updated from step 4:** 15 to 40 minutes with 5 programs at once. The tuning took 8 minutes for 12,400 runs, but the chosen rules are slower than average |
| Memory | Under 1 GB. Cases run one at a time and only summaries are kept |
| Disk | Under 200 MB |
| New packages | None |
| Your time | SPEC allows weeks 6-7, at 12-15 hours a week |

**The RBIH raw files aren't needed for M2, but we keep them,** as you decided. The simulator takes no rows from them. They use 8.0 GB, and 16 GB is free with them there.

## 10. Steps, stopping after each

1. **Tracing. Built.** The plan was that Ujani would write the first version. In the end **Claude wrote it**, at Ujani's request, and all 81 tests pass.
2. World, normal payments and `Observation`, with tests that rules can't see the truth. **Built,** before step 1 because it doesn't need tracing.
   Complaints and holds join `Observation` when they are built. Every number is in `src/muleit/sim/settings.toml`, with its source or marked `ASSUMPTION`.
3. The five criminals. Measure the real speed and memory. **Built.** Run
   [`m2-case-speed-20261226T185948Z-ec6d70e`](../runs/m2-case-speed-20261226T185948Z-ec6d70e.json), 100 cases for each tactic, seeds 20000 to 20099:
   - This first run used guessed timings. 81 to 89% of the money was already out at the complaint for the three tuning tactics.
   - Both timings were then replaced by published figures ([decision 0006](decisions/0006-timing-sources.md)) and measured again, on the same seeds: main run
     [`m2-case-speed-20261226T192922Z-55cde8c`](../runs/m2-case-speed-20261226T192922Z-55cde8c.json), Thailand's speed
     [`m2-case-speed-thai-check-20261226T192922Z-55cde8c`](../runs/m2-case-speed-thai-check-20261226T192922Z-55cde8c.json).

   Where the money is when the victim first complains, on average:

   | Tactic | Out of the system | At innocent shops | Criminal still has to move it | Left with mules as their cut | Cases with nothing left to move | The same, at Thailand's speed |
   |---|---|---|---|---|---|---|
   | Fan-out | 75% | 0% | 16% | 9% | 64 of 100 | 95 of 100 |
   | Chain | 67% | 0% | 21% | 12% | 78 of 100 | 98 of 100 |
   | Many small amounts | 76% | 0% | 14% | 9% | 69 of 100 | 95 of 100 |
   | Mix with a shop | 0% | 77% | 16% | 7% | 54 of 100 | 94 of 100 |
   | Wait, then move | 51% | 0% | 41% | 7% | 50 of 100 | 59 of 100 |

   - A full case takes about 0.13 seconds, 0.58 at the slowest, with two runs at once. Memory peaked at 52.4 MB.
   - In 315 of 500 cases only mules' cuts, scraps or money at shops are left. Section 5 now says what happens to those.
   - **Thailand's speed stays as it was,** a check on the same cases. Only about 130 of the 1,470 would still have money to move, most of them "wait, then move", so expect a wide interval.
4. Rules, mule scores, oracle and scoring. Practice cases only, including the check on the oracle. **Built. The first tuning stopped on a problem:**
   200 scored practice cases, from run [`m2-tune-20261226T203845Z-3f6d37a`](../runs/m2-tune-20261226T203845Z-3f6d37a.json), with proportional tracing:

   | Player | Best setting | Money saved, average case | Of all rupees left | Harm (budget 0.10) | People / shops held per 100 cases |
   |---|---|---|---|---|---|
   | Do nothing | | 0% | 0% | 0 | 0 / 0 |
   | First account | 100% of the reported amount | 48.1% | 30.8% | 0.026 | 7 / 6 |
   | **Follow the money (best rule)** | No limits on share or amount | 71.4% | 69.3% | 0.024 | 34 / 106 |
   | With mule scores, AUC 0.87 | Loosest level, 50%; no limit on amount | 67.3% | 67.5% | 0.019 | 34 / 148 |
   | Freeze everything (comparison) | | 85.7% | 75.4% | 10.10 | 34 / 107 |
   | Oracle | | 87.4% | 73.0% | 0.005 | 22 / 52 |

   - **The gap is 16.0 points,** with a 95% interval of 12.0 to 20.1. In rupees it is only 3.7 points.
   - **The oracle passed its check:** 1.7 points from the best possible on 100 tiny cases (run [`m2-oracle-check-20261226T202308Z-46661fa`](../runs/m2-oracle-check-20261226T202308Z-46661fa.json)).
   - **The problem: the gap comes from hiding account balances.** `Observation` has no balances, so rules guess them. Told the opening balances, "follow the money" saves 89.6%,
     2.2 points *more* than the oracle, with harm of 0.019, inside the same budget (run [`m2-why-the-gap-20261226T210419Z-3ef019a`](../runs/m2-why-the-gap-20261226T210419Z-3ef019a.json)).
     Removing the request limit, or the reporting delay, changes the average by less than 3 points.
   - So on these cases the gap mostly measures missing balances, not better decisions. And section 4 says a rule beating the oracle at equal harm means the oracle has a flaw.
   - The changes that followed are in section 11. This table is kept as the first result.

   **Second tuning, after those changes.** Same 200 practice cases, same settings. Run [`m2-tune-20261226T214341Z-132cf32`](../runs/m2-tune-20261226T214341Z-132cf32.json), proportional tracing, rules told balances:

   | Player | Best setting | Money saved, average case | Of all rupees left | Harm, average case (budget 0.10) | Harm in rupees | People / shops held per 100 cases |
   |---|---|---|---|---|---|---|
   | Do nothing | | 0% | 0% | 0 | 0 | 0 / 0 |
   | First account | 25% of the reported amount | 17.7% | 12.2% | 0.056 | 0.011 | 7 / 6 |
   | **Follow the money (best rule)** | At least ₹500, any share | 75.7% | 78.1% | 0.087 | 0.016 | 4 / 18 |
   | With mule scores, AUC 0.87 | Loosest level, 50%; at least ₹500 | 71.5% | 76.9% | 0.070 | 0.014 | 3 / 16 |
   | Freeze everything (comparison) | | 89.9% | 78.4% | 377 | 8.6 | 33 / 86 |
   | Oracle | | 89.1% | 73.2% | 0.066 | 0.012 | 30 / 66 |

   - **The gap is 13.5 points,** interval 9.2 to 18.0. That is below the 15-point pass mark. With first-in-first-out it is 11.2.
   - **Counted in rupees the oracle loses,** by 4.8 points. "Follow the money" with a 10% share limit even saves more rupees (75.5%) with less harm on both measures. So the oracle still has a weakness in large cases. The cause is below.
   - **The new condition is met as worded:** no rule inside the budget saves more in the average case. In rupees it would not be met.
   - **The gap depends on the gaps between settings.** With no minimum amount, the rule saves 89.6%, a little more than the oracle, but its harm is 0.136. The next setting, ₹500, drops it to 75.7%.
     Using each in the right share of cases to land on 0.10 would save about 79.2%, a gap of about 9.9. That is arithmetic on this run, not a run of its own.
   - **Balances hidden, reported beside it:** the best rule is the one with mule scores, at 57.5%, a gap of 31.6 points (26.5 to 36.9). "Follow the money" at ₹500 saved 60.9% but missed the budget by a hair, at 0.1003.
   - **The oracle's check on tiny cases still passes:** 1.7 points from the best (run [`m2-oracle-check-20261226T214000Z-50588fe`](../runs/m2-oracle-check-20261226T214000Z-50588fe.json)).
   - Across all 508 practice cases, too-late ones included, the best rule saved 20.6% of all stolen money. The rough government figure in section 7 is about 20%. Nothing was tuned to match it.

   **Why the oracle loses in rupees.** Run [`m2-oracle-weakness-20261227T035601Z-8b86f4b`](../runs/m2-oracle-weakness-20261227T035601Z-8b86f4b.json), same 200 cases. **Known and not fixed,** by decision on 27 December 2026.

   - The oracle only asks for money that has **arrived**. The rules ask as soon as a payment is reported, even if it is still on its way. A batch transfer can take over two hours, so the oracle starts late.
   - In 20 of 200 cases money was on its way at the complaint. There the oracle saves 69.6% of the rupees and the best rule 86.7%. In the other 180 the oracle is ahead, 75.7% to 72.1%.
   - One case, seed 32070, makes up more than the whole rupee loss: ₹8.85 lakh in transit, of which the rule saved all and the oracle ₹1.85 lakh. Without it, the two are about level (76.9% and 76.5%).
   - Letting the oracle follow payments, behind a switch that is off, takes it from 73.2% to 81.1% of rupees, ahead of the best rule's 78.1%, with the same harm (0.066).
     In the average case it goes from 89.1% to 90.5%, so the gap would go from 13.5 to 14.9 points.
   - **The check on tiny cases has the same blind spot.** The hindsight player wasn't allowed to ask for money on its way either, so the check couldn't notice. A fix would have to cover both.
5. Freeze everything and rehearse. **You approve opening the test cases.** **Not done:** closed before this step.
6. Open once, report the round, and update SPEC and the README. **Not done.**

**Edge cases tested in M2:** E1 to E14, E16 to E20 and E22. E15 needs a trained model and E21 needs festivals, so they wait for M3.

**Still needed for the full M2 gate, but not in this plan:** the basic case screen, and 5 conversations with bank staff. The conversations could start now, and
are the best chance to replace guessed delays with real ones.

## 11. Decisions made

| Question | Decision |
|---|---|
| Harm budget | Fixed at 0.10 now. SPEC says to choose it on validation data; this is stricter |
| Gymnasium and PettingZoo | Moved from M2 to M3, because nothing learns in M2 |
| Case screen and web service | A separate plan, after the simulator passes |
| RBIH raw files | Kept |

| Which cases are scored, 27 December 2026 | Only those where the criminal still has stolen money to move when the victim complains |

**About the last one.** It was changed *after* seeing how much money is left at the complaint (run `m2-case-speed-20261226T192922Z-55cde8c`), but *before* any rule
or oracle existed, so before any result. The first version set a case aside only if nothing at all was left, which mules' cuts made almost impossible.
The 15-point pass mark, the 0.10 harm budget and the Thai check did not change.

### Changes after practice results, 27 December 2026

These three came **after** seeing results on the 200 practice cases, but **before any test case was made or run**. Both problems were saved as a run before anything was fixed:
[`m2-why-the-gap-20261226T212753Z-0dac642`](../runs/m2-why-the-gap-20261226T212753Z-0dac642.json).

| What was wrong | What that run shows | Change |
|---|---|---|
| Rules had to guess balances, which made most of the gap | Told balances, "follow the money" went from 71.4% to 89.6% | Rules are told balances in the main comparison. Hidden balances are reported beside it |
| Money saved counted cases equally, but harm was added up in rupees. One large case could hide harm in many small ones | Harm per case averages 0.160 for "follow the money", 0.136 with balances and 0.015 for the oracle, but 0.024, 0.019 and 0.005 in rupees | The 0.10 budget is checked on the average per case |
| The oracle had a small limit on innocent accounts in every case, while rules were only checked on the total. It also held one innocent account at a time | Without that limit it went from 87.4% to 89.3%, at 0.069 harm per case | The oracle gets the same budget, measured the same way, and may hold several at once |

The 15-point pass mark, the 0.10 budget, the settings tried and the cases are unchanged. None of this was chosen to make the gap bigger; the first and last make it smaller.

**A new condition:** the oracle must not lose to any rule inside the same budget on the full practice cases. If it does, no test case is opened.

The harm budget, the move to M3 and the choice of scored cases differ from SPEC, as do the changes above. SPEC is updated in step 6, and until then this plan applies.

## Sources

Read on 26 December 2026, unless marked.

1. Sumsub, summarising a Times of India report, July 2026: https://sumsub.com/media/news/india-trading-scam-probe-identifies-mule-accounts/
2. FATF, Interpol and Egmont Group, *Illicit Financial Flows from Cyber-Enabled Fraud*, November 2023: https://www.fatf-gafi.org/en/publications/Methodsandtrends/illicit-financial-flows-cyber-enabled-fraud.html (read from a copy on the Bank of Russia's site)
3. The Week, August 2026: https://www.theweek.in/theweek/current/2026/08/14/the-mule-network-how-cybercriminals-exploit-bank-accounts-for-money-laundering.html
4. Telangana Today: https://telanganatoday.com/merchants-face-police-scrutiny-after-falling-prey-to-qr-code-fraud
5. UNI, 17 December 2026, opening lines only: https://www.uniindia.com/national/petrol-pump-cyber-fraud/281001
6. UK Financial Conduct Authority: https://www.fca.org.uk/publications/multi-firm-reviews/proceeds-fraud-detecting-preventing-money-mules
7. Q2, a US software seller, so weaker evidence: https://www.q2.com/blog/account-takeover-mule-account-signals
8. RBI discussion paper, 9 April 2026: https://rbi.org.in/Scripts/PublicationsView.aspx?id=23810
9. Google Pay help: https://support.google.com/pay/india/answer/7359498?hl=en
10. NPCI IMPS circular 103, **not opened yet**: https://www.npci.org.in/PDF/npci/imps/circular/IMPS-Circular-103-Enhanced-Per-Transaction-Limit-for-IMPS-Transactions-from-Rs-2-Lakh-to-Rs-5-Lakh.pdf
11. RBI's NEFT questions and answers: https://rbi.org.in/Scripts/FAQView.aspx?Id=60
12. Inc42, on NPCI's November 2026 figures, **seen only in search results**: https://inc42.com/buzz/upi-transactions-fall-2-9-mom-to-24-72-bn-in-november/
13. Free Press Journal, on a Lok Sabha reply, August 2026: https://www.freepressjournal.in/india/centre-blocks-3718-fraudulent-apps-saves-11158-crore-from-cyber-fraud
14. Westmore and Owen, *Following the Fraud: The Role of Money Mules*, RUSI, July 2025. Read 27 December 2026: https://static.rusi.org/following-the-fraud-the-role-of-money-mules.pdf
15. Chantarat and others, *The Bangkok Blueprint in Action*, October 2026. Read 27 December 2026: https://www.bot.or.th/content/dam/bot/documents/en/finsafeguard/the-bangkok-blueprint-in-action.pdf
