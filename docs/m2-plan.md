# Plan: M2, the simulator

Status: approved on 26 December 2026, with the changes written in below. Steps are done one at a time.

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

1. **Practice set:** 200 cases, using fan-out, chain and small amounts. Every setting of every rule is tried on the same cases.
2. For each rule, the setting that saves most within the harm budget is frozen. The rule that saves most is named the **best rule**.
3. **Fresh set:** 500 new cases, never used before. The frozen rules and the oracle all play them, once.

The oracle has nothing to tune. If another rule does better than the chosen one on the fresh cases, we say so, and whether the oracle would still pass against it.

## 4. The oracle

The oracle plays the same game with the answers in front of it.

| | Rules | Oracle |
|---|---|---|
| Who is a mule | No; rule 4 has an imperfect score | **Yes** |
| Stolen amount in each account | Estimate, from reported payments | **Exact** |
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
4. If no mule account is worth holding, look at innocent accounts holding stolen money, such as a shop. Hold only while the case stays inside the harm budget.
5. Keep requests back only when all 10 could still be needed. Otherwise there is no reason to wait.

*Example:* account A has ₹50,000 and usually empties in 10 minutes. B has ₹20,000 and usually empties in a day. If the bank takes an hour, B is the better choice.

### Why that is close to the best possible

- **It makes no wrong guesses.** It knows where the money is and who the mules are.
- **Holding a mule's money costs no harm,** so it never has to trade money saved against harm there.
- **What remains is luck and order:** it can't know exactly when a mule will move, and it picks one hold at a time.

**We check this instead of assuming it.** On 100 tiny practice cases, with at most 5 mules and 2 holds, the computer tries every possible choice with hindsight.
That gives the true best. The oracle passes if it is within 5 points of it on average (`ASSUMPTION`).

- If it isn't, we improve the oracle before opening the fresh cases.
- The hindsight player knows the future, so nobody could match it fully. Tiny cases don't prove the same for big ones.
- If a rule beats the oracle at equal harm, the oracle has a flaw, and the result isn't trusted.

## 5. Measuring money saved and harm

**Money saved** = stolen money held at the end ÷ stolen money still in the system when the complaint arrived.

*Example:* ₹1,00,000 is stolen and ₹60,000 is left when the victim complains. Holding ₹30,000 saves 50%.

- If nothing is left, the case is counted separately, not scored as 0%.
- The headline averages the cases equally. Otherwise a few huge scams would decide it. The rupee total is reported too.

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

## 6. The pass mark

SPEC says: **the oracle must beat the best rule by 15 or more points at equal harm.**

In plain words: both may cause at most the same harm. If the best rule saves 40% of the money, the oracle must save at least 55%. That gap is the
room a learned policy could fill. With no gap, there is nothing worth learning.

**How it is decided**

- 500 fresh, locked cases, 100 for each tactic, opened once. Their settings, seeds and code are fixed and hashed first.
- The deciding number is the average gap over all 500, at the 0.10 budget, with proportional tracing.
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

- Each change is committed with its reason before the next round. That round uses 500 new cases, and the rules are tuned again.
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
| Main runs: about 18,400, with both tracing methods | 30 minutes to 3 hours on one core |
| Checks after the test: 4 timing guesses halved and doubled, and the weaker mule scores. About 8,500 runs | 15 to 85 minutes |
| Trying every choice on 100 tiny cases | Not estimated yet. Measured in step 4 |
| Memory | Under 1 GB. Cases run one at a time and only summaries are kept |
| Disk | Under 200 MB |
| New packages | None |
| Your time | SPEC allows weeks 6-7, at 12-15 hours a week |

**The RBIH raw files aren't needed for M2, but we keep them,** as you decided. The simulator takes no rows from them. They use 8.0 GB, and 16 GB is free with them there.

## 10. Steps, stopping after each

1. **Tracing.** I write the interface and failing tests. **You write the first version**, and I review it.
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
   - **Open question for the 500-case test:** in 315 of 500 cases only mules' cuts, scraps or money at shops are left. Section 5 counts a case separately only
     when *nothing* is left, which almost never happens because of those cuts. This must be decided before any result. Nothing has been changed.
4. Rules, mule scores, oracle and scoring. Practice cases only, including the check on the oracle.
5. Freeze everything and rehearse. **You approve opening the 500 test cases.**
6. Open once, report the round, and update SPEC and the README.

**Edge cases tested in M2:** E1 to E14, E16 to E20 and E22. E15 needs a trained model and E21 needs festivals, so they wait for M3.

**Still needed for the full M2 gate, but not in this plan:** the basic case screen, and 5 conversations with bank staff. The conversations could start now, and
are the best chance to replace guessed delays with real ones.

## 11. Decisions made, 26 December 2026

| Question | Decision |
|---|---|
| Harm budget | Fixed at 0.10 now. SPEC says to choose it on validation data; this is stricter |
| Gymnasium and PettingZoo | Moved from M2 to M3, because nothing learns in M2 |
| Case screen and web service | A separate plan, after the simulator passes |
| RBIH raw files | Kept |

The first two differ from SPEC. SPEC is updated in step 6, and until then this plan applies.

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
