# Plan: the graph model on AMLworld

Status: finished. The test days were opened once, on 26 December 2026, and the network lost. See `docs/reports/amlworld-final-test.md`

Approved on 24 December 2026: the M1 gate wording and step 1. Later steps need approval one at a time.
The rules below were committed in `a51edf8`, before anything was downloaded. Since then the results
of each step have been added. Details the rules left open, such as the tree settings and the sampler's
choice of payments, were each fixed before the results they affect. The graph network
has been trained with each of its 6 settings, then with 4 more seeds at the chosen one and 3 with shuffled links. It was scored on validation, then once on the test days. Our own figures name their run; the rest are published by others, with a source, or marked as estimates.

## The question

Does a graph neural network find laundering payments better than the best simpler model, and is that
because it uses who pays whom?

**What to expect.** It could go either way, and a draw is likely. In the published results, one graph
network beats boosted trees with link features, 68% against 63% F1, but it trained on a large GPU with
100 neighbours at each step. We use the same design with far fewer neighbours, on a laptop, and without
letting it see later payments.

## 1. The data

IBM AMLworld, file set **HI-Small** only. It is fully synthetic, so results say nothing about real banks.

| | |
|---|---|
| Source | Kaggle, `ealtman2019/ibm-transactions-for-anti-money-laundering-aml`, version 8 |
| Licence | Community Data License Agreement, Sharing 1.0. It allows commercial use. Anyone who republishes the data must do so under the same licence |
| Trained models | The licence puts no conditions on "Results". I read that as covering trained weights, but that is not legal advice. We won't ship them anyway: they learned an invented world |
| Download | `HI-Small_Trans.csv`, 476 MB. One file |
| Not downloaded | `HI-Small_accounts.csv` (account and owner details, not needed), `HI-Small_Patterns.txt` (it lists laundering payments, so it is an answer sheet), and all Medium and Large files (up to 17 GB each) |
| Size | 5,078,345 payments, about 515,000 accounts, 5,177 laundering payments: 0.10% |

### Cost on this Mac (M1, 8 GB memory, 8.6 GB disk free)

| | Size | Basis |
|---|---|---|
| Raw file | 0.48 GB | Downloaded |
| Prepared tables | about 0.3 GB | Estimate |
| PyTorch, PyTorch Geometric and its sampler | about 0.6 GB (PyTorch's download is 125 MB) | Estimate |
| Models, scores and runs | about 0.2 GB | Estimate |
| **Total** | **about 1.6 GB, leaving about 7 GB** | |

**Space is tighter than planned.** After the download, 6.6 GB was free, not the 8.1 GB I expected. The extra
1.5 GB or so went mostly to two new 1 GB swap files that macOS made because memory was full. The remaining
steps need about 1.1 GB, which would leave about 5.5 GB.

**Disk rule:** before each download, install or large write, the size is checked first. If it would leave
less than 5 GB free, the step stops and I ask you. The download code enforces this.

The sampler `pyg-lib` 0.10.0 has a Mac version for PyTorch 2.15, but not for 2.16. So we pin 2.15 and
try it on a ten-payment example first.

**Training time: my guess was 10 to 25 hours in total. The timing below replaces it.** The guess
was higher than my first guess of 5 to 13, because the stronger design does more work for each payment.

- The authors' simpler network took 12,510 seconds on an RTX 3090 GPU just to read links both ways.
  Copying that setup here would take days, so we don't.
- We sample 15 and 10 neighbours, not 100 and 100. We train on every laundering payment and 100 ordinary
  payments for each one.
- That was 15 runs as first planned: 6 settings, 4 more seeds with real links and 5 with shuffled links (now 3). The best setting's own run
  counts as the first seed, as it did for the trees.
- **Timed on 24 December 2026: 9 to 52 hours for step 5, over the limit.** Run `amlworld-timing-20261224T170624Z-bbbba35`.
  A pass is 255,530 payments, about 250 batches. One batch takes 1.3 seconds at width 20 and 2.4 at width 40, and
  reads about 95,000 links. The low figure is 4 passes for every training run, the high one 20.
- The Mac's graphics chip took longer for each batch, run `amlworld-timing-20261224T170401Z-113b476`.
- **A mistake, corrected:** that run and `amlworld-timing-20261224T170302Z-113b476` forecast far more hours, because my script used all 2.77 million
  payments in each pass and ignored the limit above. Their batch times are right, their totals are not.
- **Decided on 24 December 2026, before any validation score for the network:** keep 100, and accept more than 12
  hours. 40 would have taken 5 to 25 hours, but with the same 20-pass limit it would also cut the training steps
  by about 60%.
- We time one short run before any validation result exists. **If the forecast is over 12 hours, I stop
  and ask you.** Any change to make it faster, such as fewer neighbours, is made then or not at all, and
  applies to real and shuffled links alike.

## 2. What is predicted

**Payments, not accounts.** Each payment is laundering or not. The labels are on payments, and the
published results use them that way. This is a different task from RBIH, so the two are never averaged or
put in one table.

**When it is judged:** as the payment arrives. A model may use that payment itself, and other payments from
**earlier minutes** only.

### Payments with the same timestamp

Times in the file are to the minute, so we can't tell which of two payments in one minute came first. **They
don't see each other.** This holds even for the same two accounts, and row order is never used to break
the tie, because the order of rows could itself give something away.

- Every model gets its history from one shared function, `earlier`, so the rule can't differ between them.
- The cost: when money arrives and leaves within one minute, we miss the link. Step 1 counts how often
  payments share a minute with another payment of the same account.
- **Tests:** `test_payments_in_the_same_minute_do_not_see_each_other` and
  `test_changing_a_later_payment_changes_nothing_earlier`, written in step 1 for the shared function. The
  link features and the graph sampler each get the same two tests when they are built.

### Label delay

A bank wouldn't know straight away that yesterday's payment was laundering. It may take weeks or months.

- **Past labels are never an input**, for the account, its partners or the payment itself. This covers
  things built from labels too, such as "share of this account's earlier payments that were laundering".
  A test changes every label and checks that no input changes.
- Labels are used only to train, on 1-6 September, and to choose settings, on 7-8 September. Models are not
  updated during the test days.
- **What this doesn't solve:** training on 6 September's labels and scoring 7 September assumes the bank
  learned them overnight. Ten days of data can't imitate a delay of weeks. Every report must say that a real
  bank would probably do worse.
- As a small check, deciding nothing, the best simpler model is also trained on 1-4 September only and scored
  on validation. That shows what two more days of delay cost.

### Published results on HI-Small

F1 on laundering payments, in percent.

| Model | F1 | Source |
|---|---|---|
| Plain graph network (GIN) | 28.7 ± 1.1 | [1], [2] |
| GIN reading links both ways | 46.8 ± 5.0 | [2] |
| PNA, a stronger graph network | 56.8 ± 2.4 | [1], [2] |
| LightGBM with link features | 62.9 ± 0.3 | [1] |
| **XGBoost with link features** | **63.2 ± 0.2** | [1] |
| Multi-GIN: GIN with both-way links, port numbers and ego IDs | 57.2 ± 5.0 | [2] |
| Multi-GIN with edge updates | 64.8 ± 1.2 | [2] |
| **Multi-PNA with edge updates, the best in [2]** | **68.2 ± 2.7** | [2] |

**We can't compare ourselves with these directly**, for two reasons:

1. **Their test period appears to include the broken last days.** The authors' code splits by whole days
   and doesn't remove the end. From the published daily totals, I infer that their test set is 9 September
   onwards. An independent study found this raised F1 by 20-35% [4].
2. **Their graph networks can see later payments.** Their test graph holds every payment, including those
   after the one being judged.

We report F1 beside theirs for context, with this warning next to it. It decides nothing.

## 3. Checks before any model

### A. Cut-off or incomplete days: no labels

**What you heard is right.** 99.98% of payments fall on 1-10 September. The other 1,108 run from 11 to 18
September, and 57-73% of them are laundering each day [3]. A second study found 59-60% overall [4].
Ordinary payments stop, while laundering already under way runs on. That is 0.02% of the payments but
about 12-16% of all laundering, by my arithmetic. "It's after 10 September" would be almost enough to win.

SPEC calls this undocumented. That's not quite right: Kaggle's own page mentions it, and says those
payments are *all* laundering. The two studies disagree, so we measure it ourselves, after the test is open.

The check reads times, accounts and payment types, **never the label column**:

- Compare each day with the median of 1-6 September, weekdays and weekends separately.
- Count payments, active accounts, hours covered and the mix of payment types.
- **Below 50% of normal, or with hours missing: the day is excluded.** Above 200%: reported to you, not removed.
- Also count exact duplicates, blank values and payments from an account to itself.

11-18 September are excluded whatever the check says. If it fails any day from 1 to 10 September, I stop
and show you before splitting.

#### Result: 1-10 September pass, 11-18 September fail

Run `amlworld-days-20261224T145506Z-f990ba2`. The label column was never loaded. "Normal" is the median of 1-6
September, for weekdays or weekends.

| Day | Payments | Payments, % of normal | Active accounts, % of normal | Hours with payments | Result |
|---|---|---|---|---|---|
| Thu 1 | 1,114,921 | 180% | 151% | 24 | Pass, but see below |
| Fri 2 | 754,449 | 122% | 122% | 24 | Pass |
| Sat 3 | 207,382 | 100% | 100% | 24 | Pass |
| Sun 4 | 207,430 | 100% | 100% | 24 | Pass |
| Mon 5 | 482,650 | 78% | 78% | 24 | Pass |
| Tue 6 | 482,089 | 78% | 78% | 24 | Pass |
| Wed 7 | 482,751 | 78% | 78% | 24 | Pass |
| Thu 8 | 482,773 | 78% | 78% | 24 | Pass |
| Fri 9 | 654,467 | 106% | 120% | 24 | Pass |
| Sat 10 | 208,325 | 100% | 101% | 24 | Pass |
| **11-18** | **1,108 in total** | **0.2% or less** | **0.2% or less** | 7-24 | **Fail, excluded** |

- **The split stands.** No day from 1 to 10 September is cut off. The totals match the published ones [3].
- **The last days look different without any label.** All 1,108 payments are ACH, against 8-15% on other days.
  So ACH may be a giveaway too. Check B will show that on training days.
- **1 September is not a normal day, though it passes.** 43% of its payments, about 481,000, are of a type
  called "Reinvestment" that never appears again. It looks like the generator starting up. It also lifts the
  weekday median, which is why ordinary weekdays show 78%.
- **The file is not in time order**, so it must be sorted. `earlier` refuses unsorted payments.
- **15.4% of payments (781,953) share a minute** with another payment of the same sender or receiver, so
  that much nearby history is hidden by the same-minute rule. In only 0.6% (29,918) did the sender also
  receive money in that minute, which is the case that matters most for money passed straight on.
- 591,212 payments, 11.6%, go from an account to itself.
- There are no blank values and 9 exact copies. The copies stay: two equal payments in one minute can be
  real, and copies always fall in the same set.

### B. Days or columns that give the answer away: training days only

Uses labels from 1-6 September. Trains on days 1-4 and scores days 5-6.

| Check | Stop and ask you if |
|---|---|
| Laundering rate for each day and hour | Any day is over 3 times, or under a third of, the training average |
| One small model per column | A single column reaches half the PR-AUC of all columns together |
| Shortcut model: account ID, bank ID, row number and time only | It beats random by more than 5 times |
| Each payment type and currency | A type has 1,000+ payments and no laundering, or holds over half of all laundering |

I expect payment type to be flagged. It is something a bank would really know, so it may be fair to keep.
But if so, part of any score comes from how IBM's generator works, and the report must say that. **You
decide before any graph training, and every model gets the same columns.**

IDs, row number, date and day number are never inputs. Hour of day is, if it passes.

#### Result: file order, account numbers and payment type were flagged

Runs `amlworld-giveaway-20261224T150031Z-e5ff6df` and, to explain the shortcut flag, `amlworld-row-order-20261224T150351Z-4ba2869`.
Only 1-6 September labels were used: 2,530 laundering payments, 0.078%. The scores are on 5-6 September, which
have 1,002. A random score would be 0.001.

| Check | Result |
|---|---|
| Days | **Pass.** 0.029% to 0.196%, against an average of 0.078%. 1 September is close to the lower limit of 0.026% |
| Single columns | **Pass.** The highest is payment type at 0.007. The limit was 0.022, half of 0.045 for all columns together |
| Shortcut model | **Flagged.** 0.384, which is 369 times chance. The limit was 5 |
| Payment types | **Flagged.** ACH has 83% of all laundering. Wire (104,890 payments) and Reinvestment (481,056) have none |
| Currencies | **Pass** |

**1. File order and account numbers give answers away.** A model that sees only these scores over 8 times
higher than one that sees every real payment column.

| What the model sees | PR-AUC | Times chance |
|---|---|---|
| File order only | 0.226 | 218 |
| Account and bank numbers, and time | 0.069 | 66 |
| The same, with each account and bank given a random number | 0.010 | 10 |
| Time only | 0.001 | 1 |

- **File order:** after a laundering line, the next line is laundering 13.4% of the time. After a normal one,
  0.07%. The generator seems to write schemes out together.
- **Account numbers:** the pattern is mostly in the numbers themselves, since random numbers remove most of it.
  What remains is probably the model remembering accounts that launder repeatedly.
- **None of these was ever going to be an input.** But file order could still get in indirectly, for
  example if the sampler picks between payments in the same minute by their position.

**2. The payment columns are mostly a payment type detector.** Without payment type, their score falls from
0.045 to 0.005. My one-column rule missed this, because payment type is weak alone and strong with the others.

**3. Reinvestment teaches nothing useful.** It appears only on 1 September and is never laundering. Training
without it scored 0.050 instead of 0.045. That gap is small, has no interval, and isn't the reason to remove it.

**4. Many of the same accounts come back.** 49% of laundering on 5-6 September involves an account already seen
laundering on days 1-4. So a good score may partly mean "recognised a busy account", not "found a new one".

#### Decided on 24 December 2026, before step 3

| Question | Decision |
|---|---|
| File order and account numbers | When payments are loaded: mix the order inside each minute with a fixed seed, give accounts random numbers, and drop the row number. Test that doing it with another seed changes no input to models 1-3. The locked files stay as they are |
| Payment type | Keep it for every model, since a bank knows it. **Also report PR-AUC on ACH payments alone**, to show whether a model does more than spot ACH. It decides nothing |
| Reinvestment | Remove it everywhere, including from account history. All of it is on 1 September, so validation and test are unchanged |
| Repeat accounts | Report laundering between accounts not seen laundering in training separately. It decides nothing |
| Other columns | Keep all of them. Dropping some scored slightly higher here, but choosing on that would be tuning |

## 4. The split

| Set | Days | Payments | Used for |
|---|---|---|---|
| Training | 1-6 September | 3,248,921 | Fitting |
| Validation | 7-8 September | 965,524 | Settings, when to stop, choosing the best simpler model |
| **Test, locked** | **9-10 September** | 862,792 | Opened once |
| Excluded | 11-18 September | 1,108 | Described after the test, never scored |

- One script reads the raw file and writes the test labels to a separate file. It prints no laundering
  count for the test days.
- Locked on 24 December 2026, before any label was used: `locked/amlworld-test.json`.
- Its hash goes in `locked/`, with an opening log, as for RBIH. The loader refuses to open it until the
  final plan is approved and committed.
- Payments on days 7-10 can still use earlier payments as history, as they would in a bank. They can't use
  earlier labels.

**Limits.** Ten days is short. Payments on day 1 have almost no history. Many accounts appear in both
training and test, so this tests later days, not new customers.

## 5. The comparison

| Model | What it sees |
|---|---|
| 1. Logistic regression | The payment: amount, currencies, type, hour, same bank or not |
| 2. Boosted trees | The same |
| 3. Boosted trees with link features | Also the history of both accounts: payments in and out, different partners, amounts, time since last payment, whether this pair has paid before, money passed straight on, and averages over their partners |
| 4. Graph network | The payment, plus sampled earlier payments up to two steps away |
| 5. Graph network, **shuffled links** | The same design, settings and training, with false connections and 3 seeds |

**Keeping it fair**

- Models 3 and 4 both look two steps out, and only at earlier minutes.
- **The best simpler model** is whichever of models 1-3 has the highest validation PR-AUC. It is frozen
  before the test, so the network must beat our strongest simple model, not a weak one.
- The list of link features is committed before model 3 is scored, and nothing is added after.

### The graph network, fixed now

The most accurate design in the authors' two papers, Multi-PNA with edge updates [2]. Two layers. Newer papers
claim gains over it; I haven't checked those on HI-Small under the same split.

| Part | Included? | What it does, and why |
|---|---|---|
| PNA layers | Yes | Each account summarises its payments by mean, smallest, largest and spread, not just a sum. PNA scored 56.8 against 28.7 for plain GIN |
| Reverse message passing | **Yes** | Lets an account see money it sent as well as money it received. Without it, fan-out is nearly invisible. GIN rose from 28.7 to 46.8 |
| Port numbering | **Yes** | Numbers each account's partners by when they first appeared. This separates ten payments to one partner from one payment each to ten. GIN with both-way links rose from 46.8 to 56.9 |
| Ego IDs | **Yes** | Marks the two accounts in the payment being scored, so the network can tell when money comes back to them in a loop. In the authors' made-up pattern tests this helped most with loops and with money that spreads out and comes back together. On HI-Small it added almost nothing on top of ports (56.9 to 57.2). It costs one yes/no input, so I include it for a complete match with the published design |
| Edge updates | **Yes** | Updates what is known about each payment, not only each account. We are scoring payments. Multi-GIN rose from 57.2 to 64.8 |
| Attention | No | Not in the best published design. The attention version has no published HI-Small score in [2] |
| Account IDs | No | It would memorise accounts |

**Port numbers follow the same time rule.** A partner's number is one more than the number of different
partners first seen in earlier minutes. Partners first seen in the same minute share a number.

#### Which earlier payments it samples, fixed now

**The most recent ones,** in both directions and at both steps: for each account, the last 15 payments in and
the last 15 out, then 10 and 10 for each account one step away (`temporal_strategy="last"`).

- **Why:** money being laundered usually moves on quickly, so the latest payments are the ones most likely to
  belong to the same scheme. It also gives the same sample every time, so a score can be repeated.
- **Rejected:** a random sample of all earlier payments, as the authors do. It would show more of a busy
  account's past, but most of it would be old, and scores would change from one run to the next.
- **The cost:** for a very busy account, 15 payments may cover only a few minutes. The boosted trees with link
  features see totals over the whole history, so they have an advantage there. We don't add those totals to the
  network, because the design is fixed.
- When the cut-off falls inside a minute, which payments are kept depends on the seeded random order, never
  on the file's order.

#### PyTorch Geometric's time rule is not ours

Checked in the source of `pyg-lib` 0.10.0 (`neighbor_kernel.cpp`) and PyTorch Geometric 2.8.1, without installing
them. **The sampler keeps neighbours with an equal time.** It uses `upper_bound`, and one help text says
"earlier or equal". Left alone, a payment could see others in its own minute, and itself.

| Rule | How it is enforced |
|---|---|
| Strictly earlier minutes | Times are whole minutes, and the sampler is asked for payments up to **one minute before** the payment being scored. "Equal or earlier" than that is strictly earlier than the payment |
| The same at the second step | The sampler compares both steps with the time of the payment being scored, so the shift covers both. A second-step payment may be later than the first-step one it hangs from, but never as late as the scored payment |
| Never its own neighbour | Follows from the first rule, but is tested separately by payment number |
| One copy of each account | With time rules on, the sampler builds separate samples for the sender and the receiver, so an account in both appears twice and a loop looks broken. We merge copies within each scored payment, drop repeated payments, and mark ego IDs after merging |

**A second guard:** after every batch, the code checks that all sampled payments are earlier than the one being
scored, and stops if any isn't.

**Tests, all through the real sampler and not a stand-in.** They are the first thing written in step 4, and must
pass before any training:

- `test_the_sampler_keeps_equal_times_unless_shifted`: shows the problem is real, and warns us if a new version
  changes it.
- `test_no_same_minute_payment_one_step_away` and `test_no_same_minute_payment_two_steps_away`, in both directions.
- `test_a_payment_is_never_its_own_neighbour`, including when an identical payment is made in the same minute.
- `test_changing_a_later_payment_changes_no_sample`.
- `test_the_sampler_takes_the_most_recent_payments`.
- `test_an_account_reached_from_both_ends_is_one_node`.

If any can't be made to pass with this sampler, I stop and ask you before writing our own.

**Done in step 4: all pass**, in `tests/models/test_amlworld_graph.py`. They also caught a mistake in my first
version. The sampler sorts its own copy of the links and returns places in that copy, not our payment numbers.
Used directly, they point to the wrong payments. The code now converts them, and a test checks that every link
joins the right accounts.

#### Details fixed in step 4, before any validation score

- **Each payment's inputs** are the same seven the simpler models see, plus its partner number and how long before
  the scored payment it happened. The time gap replaces the authors' plain timestamp, which would mean new values on
  later days.
- **The scored payment is not a link in its own graph.** Its inputs join at the end and are updated like any
  other payment's. The authors' code leaves it in the graph; our time rule doesn't allow that.
- **Scaling** uses training payments only. Amounts, partner numbers and time gaps are put on a log scale first.
- **Links whose results are never read are skipped** in the second layer. A test shows the scores are the same.
  One small difference remains: in training, that layer's normalisation uses only the scored accounts.
- Two directions, averaged, each with its own weights, as in the authors' code.

**Nothing is added, removed or swapped after a validation result is seen.** If it does badly, that is the
result. A bug may be fixed only if a failing test shows it, and the report must say so.

### Tuning budget, fixed now

| Model | Settings tried: 6 each | Final seeds |
|---|---|---|
| Logistic regression | Strength of regularisation, C: 0.001, 0.01, 0.1, 1, 10, 100 | 1; the fit has no randomness |
| Boosted trees | Depth 4, 6 or 8, with learning rate 0.05 or 0.1 | 5 |
| Boosted trees with link features | The same six | 5 |
| Graph network | Width 20 or 40, with learning rate 0.0003, 0.0006 or 0.002 | 5 |
| Shuffled links | None. It takes the network's chosen settings | 3, changed from 5 on 26 December 2026 |

- Each setting is tried once with the same seed, fitted on 1-6 September and scored by PR-AUC on 7-8
  September. The highest wins.
- Trees may grow to 1,000 rounds and the network may train for 20 passes. Both stop early on the same
  validation sample: after 50 rounds, or 3 passes, without improvement.
- The validation sample used for stopping early holds every laundering payment and 100,000 normal ones, with
  the normal ones weighted back up to their real share.
- **In every model, laundering payments are weighted 7 times** when training.
- Fixed for the trees: each round sees 80% of payments and 80% of columns, and leaves use XGBoost's default
  minimum weight of 1. These, and the list of link features below, were committed before any validation score.
- Fixed for the network: 15 and 10 neighbours, 1,024 payments a batch and dropout 0.1. The network's values sit inside the ranges the authors searched [1], or close
  to their chosen ones.
- **Equal tries, not equal time.** The network will use far more computing than the others, and the report
  gives the time for each.
- Giving shuffled links the settings chosen for real links could slightly favour real links. The report says so.
- Five seeds is above your minimum of three. The shuffled links have three, see below.

### Training rules for the network, fixed before training

Added on 24 December 2026, before any validation score for the network.

1. **Each pass** uses all 2,530 laundering payments and 253,000 normal ones, drawn fresh. Each normal payment counts
   about 10.9 times, which brings them back to their real share. Laundering counts 7 times, as in every model.
2. **The validation sample for stopping early never changes.** It is the trees' own sample, used for every pass,
   setting and seed, with real and shuffled links.
3. **The loss is averaged by total weight** in each batch, so the weights don't change the effective learning rate.
4. **Everything needed to resume is saved after each pass:** model, optimiser, random state, best model and
   early-stopping count. A pause drops the unfinished pass, and resuming repeats it exactly. Tests check that a stopped
   and resumed run ends the same as an uninterrupted one. Resuming is refused if the training code has changed.
5. **If a run reaches 20 passes while still improving, that is reported as a limitation.** It is never extended.
   "Still improving" means the best pass was one of the last three, so early stopping had not ended it.
6. **First, a memorising check.** The network trains on 32 laundering and 224 normal training payments, again and
   again, at both widths and learning rate 0.002. It passes if PR-AUC on those same payments reaches 0.99 within 400
   steps. If either width fails, I look for a bug before the long run. This score says nothing about quality.
7. **Only the 6 settings run first.** Their results and a new forecast come before the other 9 runs, which need approval.

| To | Command |
|---|---|
| Pause | `uv run python -m muleit.models.amlworld_graph_train pause` |
| Start or resume | `uv run python -m muleit.models.amlworld_graph_train resume` |
| The 3 shuffled runs | The same two, with `amlworld_graph_seeds` in place of `amlworld_graph_train` |

Training keeps the Mac awake, and stops if free disk space falls below 5 GB. Closing the lid still puts it to sleep.

#### Result: width 40 and learning rate 0.002 chosen

Run `amlworld-graph-tuning-20261224T171804Z-54158bb`. Validation, 7-8 September, one training seed. Not a final result.

| Width | Learning rate | PR-AUC | Passes | Best pass | Hours |
|---|---|---|---|---|---|
| 20 | 0.0003 | 0.486 | 17 | 14 | 1.9 |
| 20 | 0.0006 | 0.508 | 20 | 17 | 2.1 |
| 20 | 0.002 | 0.479 | 8 | 5 | 0.8 |
| 40 | 0.0003 | 0.417 | 9 | 6 | 1.7 |
| 40 | 0.0006 | 0.540 | 16 | 13 | 2.8 |
| **40** | **0.002** | **0.549** | 15 | 12 | 2.6 |

- **Level with the trees so far, not ahead.** The trees with link features scored 0.545 (0.461 to 0.619) on the same
  days, run `amlworld-simple-20261224T153556Z-da66881`. The network's 0.549 is one seed and has no interval yet.
- It is also the best of 6 tries on the days that chose it, so it is probably a little high. The trees' settings
  were chosen the same way.
- **The chosen setting is the largest of both ranges**, so a better one may lie outside them. That is a limitation.
  The ranges were fixed first, so nothing is added.
- No setting was still improving when it reached 20 passes.
- The early-stopping score once fell by 0.13 from one pass to the next, so differences between settings may partly be luck.

**Forecast for the other 9 runs, as made then: about 24 hours, from 13 to 31.** The chosen setting took 588 seconds a pass and 655 to
score validation. The middle figure assumes 15 passes a run, as this one took; the range is 8 to 20 passes. It
assumes shuffled links take as long as real ones, which has not been timed.

#### Result: 5 seeds with real links

Run `amlworld-real-seeds-20261225T184132Z-dd2bc73`. Validation, 7-8 September. Not a final result.

| Seed | PR-AUC | Passes | Best pass | Hours |
|---|---|---|---|---|
| 1, from the 6 settings | 0.549 | 15 | 12 | 2.6 |
| 2 | 0.513 | 11 | 8 | 2.3 |
| 3 | 0.529 | 10 | 7 | 2.2 |
| 4 | 0.533 | 10 | 7 | 2.2 |
| 5 | 0.546 | 14 | 11 | 3.4 |
| **Average (95% interval)** | **0.534 (0.448 to 0.612)** | | | |
| Trees with link features, 5 seeds | 0.545 (0.461 to 0.619) | | | |

**Network minus trees: -0.011 (-0.033 to +0.010).** The interval includes 0, so on validation we could not show that
the network is better or worse. No seed was still improving when it stopped. Seed 1 also chose the setting, so
its score may be a little high. This decides nothing; the locked days do.

#### Result: 3 seeds with shuffled links

Run `amlworld-shuffled-seeds-20261225T191445Z-86be44e`. Validation, 7-8 September. Not a final result.

| Seed | PR-AUC | Passes | Best pass | Hours |
|---|---|---|---|---|
| 1 | 0.350 | 7 | 4 | 1.7 |
| 2 | 0.393 | 18 | 15 | 3.3 |
| 3 | 0.403 | 19 | 16 | 3.5 |
| **Average (95% interval)** | **0.382 (0.301 to 0.458)** | | | |
| Real links, 5 seeds | 0.534 (0.448 to 0.612) | | | |

**Real minus shuffled: 0.152 (0.112 to 0.203).** The whole interval is above 0, so on validation the network used which
accounts were joined. The rules are in "Shuffled links" below.

- **Seed 1 stopped early**, after 7 passes, and scored lowest. Seeds 2 and 3 trained for longer than any run with real links
  and still scored about 0.11 or more below the lowest of those.
- **Much is left without real links.** Trees with no link features scored 0.069 on the same days (run
  `amlworld-simple-20261224T153556Z-da66881`). The shuffled network's 0.382 fits with repeat payments and activity
  helping a lot by themselves, but they are different kinds of model, so this is not a clean comparison.
- No seed was still improving when it stopped, by rule 5 above.
- The settings were chosen for real links, which could slightly favour them. Three seeds make the interval less certain.
- **This doesn't make the network better than the trees.** The trees get the links too, as features, and score level with it.
- This run works out network minus trees again: -0.011 (-0.034 to +0.011). The last digits of the interval differ from
  the run above because the random draws come in a different order. The scores are the same.

### Link features for model 3, fixed now

34 inputs in `src/muleit/models/amlworld_inputs.py`. All use earlier minutes only.

| For the sender and for the receiver (15 each) | |
|---|---|
| Payments sent and received | In all earlier days, and in the last 24 hours |
| Different partners | Paid, and paid by |
| Average amount | Sent and received |
| Time since the last payment | Sent and received |
| ACH payments | Sent and received |
| Two steps away | How much the accounts that paid it had sent and received, and how much the accounts it paid had received, at the time of those payments |

| For the pair (4) | |
|---|---|
| Earlier payments | The same way, and back the other way |
| Time since the last | The same way |
| Money passed on | What the sender received in the last 24 hours, divided by this amount |

ACH counts are included because the network can see the type of each earlier payment too. Amounts are not
converted between currencies, for either model. That may hurt both.

### Shuffled links

**Changed on 26 December 2026, before any shuffled score existed.** The first version was withdrawn part-way through
its first training pass. It had produced no score, on any day.

#### Why the first shuffle was withdrawn

It swapped receivers payment by payment, within each hour and payment type
(run `amlworld-links-20261225T060817Z-a558ebd`). Real accounts mostly pay the same few partners again and again. That
shuffle sent every repeat payment to a different stranger, which did two things:

- **It wasn't a fair control.** It removed repeat payments as well as real links. A lower score could have come
  from either.
- **It didn't fit on this Mac.** In a rough check of 6 batches, not saved as a run, each batch reached about 11 times as
  many accounts. Training needed up to 19 GB of memory, on 8 GB.

#### The rules now

1. **What is swapped.** A pair is one sender and one receiver, with every payment between them in that direction. Two
   pairs swap receivers and take all their payments with them, so repeat payments still go to one partner.
2. **Which pairs may swap.** Only pairs with exactly the same number of payments and the same main payment type.
   Those are sorted by the day of their first payment, the day of their last, then the minute of their first. Each
   pair picks at random among its 20 nearest on either side, looking twice as far after every 10 failed picks.
3. **When a swap is refused.** If either new pair would be one account paying itself, a pair that really exists, or a
   false pair already in use. So no pairs are merged. After 100 failed picks a pair keeps its real receiver.
4. **What never changes:** each payment's sender, amounts, time, type and label, and how many payments and partners
   each account has. Real payments to oneself stay as they are.
5. **Seeding.** Training seed `s`, now 1, 2 or 3, gets its own shuffle from `np.random.default_rng([20261224, s])`.
6. **The payment's own seven inputs stay with it,** including whether the two banks are the same. For a swapped
   payment that still describes the real pair, so it is one yes/no trace of the real links. If it matters, it helps
   the shuffled network.
7. Port numbers, ego IDs, degree counts and scales are all worked out again from the false links. The scored
   payment's receiver is false too.
8. **On the test days,** pairs already met by 8 September keep the false receiver they had in training. Pairs that
   first appear on 9 or 10 September swap among themselves, by the same rules.

Matching uses each pair's whole history, including later payments. That is allowed because this is a control, not a
model input: it decides only which false partner an account gets.

#### Does it do its job? Yes, on every limit

Run `amlworld-shuffle-check-20261225T184932Z-6a552bf`. The limits were committed in `6a552bf`, before it was measured. No
training: 14 batches with labels that were all zero, then the network was thrown away.

| Check | Limit | Real links | Shuffles 1, 2 and 3 |
|---|---|---|---|
| Accounts per batch | At most 2 times real links | 28,173 | 27,701 to 27,846 (0.98 to 0.99 times) |
| Payments between different accounts that are now false | At least 90% | | 99.96% |
| Merged pairs, or new payments to oneself | None | | None |
| Written to swap in 12 batches | At most 1 GB | 0.06 GB | 0.00 GB |
| Forecast for the 3 runs | Under 18 hours | | 7.1 hours, or 11.6 if all use 20 passes |

"False" means the two accounts never really paid each other in that direction. Of 611,068 pairs, 61 to 72 found no
partner and kept their real one.

**Real-links training is unaffected.** The first pass of seed 1 was repeated with the new code. Its loss and
early-stopping score match the saved run to every digit, run `amlworld-repeat-20261225T185353Z-8fd458c`.

#### Three shuffled seeds instead of five

- **Why:** time. This is a supporting check, not the deciding number, and each run takes 2 to 3 hours. Three is the
  minimum agreed at the start.
- **The cost:** the interval covers luck in only three trainings and shuffles, so it is less certain and may be too narrow.
- The network with real links and the trees keep five each, so the deciding number is unchanged.
- The number was cut before any shuffled score existed, so no result influenced it.

#### What this shuffle can and can't show

It asks one thing: **does it matter which account is at the other end?**

- **It keeps** repeat payments, how many payments and partners each account has, and everything an account sends.
- **It breaks** which two accounts are joined. So it also breaks money coming back, loops, shared partners, what
  a partner did before, and the match between the money an account receives and the money it sends on.
- **If real links score higher,** the network used something in that second list. We can't say which part.
- **If they don't,** we could not show that it matters which accounts are joined. The network may still use repeat
  payments or partner counts, which this shuffle keeps. So we may not say that it "ignores the graph".

## 6. What decides it

**One number: PR-AUC of the graph network minus PR-AUC of the best simpler model, on 9-10 September.**

PR-AUC, because laundering is rare and F1 depends on a chosen threshold. It is averaged over the seeds.

### The 95% interval

Payments in one laundering scheme are found or missed together. Treating them as separate would make us
look more certain than we are. So **payments are resampled in groups, never one by one.**

1. **Laundering groups.** Take the laundering payments in the days being scored. Two belong to the same
   group if they share an account, as sender or receiver. This repeats, so if A pays B and B pays C, all
   are one group. An account's ID includes its bank.
2. **Normal payments** go with the account that sent them. If that account is in a laundering group, its
   normal payments move with that group. Otherwise, all payments from one sender form their own group.
3. So every payment is in exactly one group. Groups are drawn with replacement, as many as there are, 2,000
   times. If a group is drawn twice, all its payments count twice.
4. Each draw also picks training seeds with replacement, so the interval covers luck in training too.
5. Both models are scored on the same draw, and we keep the difference. The interval is the middle 95%.

The groups come from the real links, also when scoring shuffled links. Labels are used here only to measure
a finished score, never as an input.

**Limits.** A scheme that spreads over unconnected accounts is split into several groups, and two schemes
that share a busy account are joined. Normal payments are grouped by sender only, not by receiver too:
joining both would link almost everyone into one group. **If one group holds over 20% of the laundering
in validation, I stop and ask**, because the interval could then rest on one scheme. The report gives the
number of groups and the largest one.

| Result | Rule | Wording, fixed now |
|---|---|---|
| **Win** | Whole interval above 0 | "On synthetic AMLworld data, our graph network ranked laundering payments better than [best simpler model]: PR-AUC higher by X (low to high)." |
| **Draw** | Interval includes 0 | "On synthetic AMLworld data, we could not show that our graph network was better or worse than [best simpler model]: difference X (low to high). We recommend the simpler model." |
| **Loss** | Whole interval below 0 | "On synthetic AMLworld data, our graph network was worse than [best simpler model]: PR-AUC lower by X (low to high). We recommend the simpler model." |

**A second sentence is always added**, from real links minus shuffled links, using the same kind of interval:

- Whole interval above 0: "It used which accounts were joined: when similar pairs of accounts swapped partners, it
  scored lower by Y (low to high, 3 shuffles)."
- Otherwise: "We could not show that it used which accounts were joined, beyond repeat payments and how active each
  account was (difference Y, low to high, 3 shuffles)." **After a win, this means we may not say that knowing
  who pays whom was the reason.**

This wording was changed on 26 December 2026, with the shuffle and before any shuffled score. The first version said "who
pays whom", which claims more than this shuffle tests.

Also reported, but deciding nothing: laundering found in the top 100 and top 1,000 payments, F1 at a
threshold chosen on validation, results for each day and seed, and the training time.

**After the test:** no retuning, no second network and no other file set, whatever the result.

## 7. The M1 gate

Approved and applied to SPEC.md.

**Before:**

> Q1 answered on held-out accounts, 5 seeds; shortcut test clean. Graph model compared with boosted trees
> on both datasets, reported separately. **Add to resume**

**Now:**

> **RBIH:** Q1 answered once on locked accounts, 5 seeds, shortcut test clean, and links checked against
> shuffled links. **AMLworld:** a graph network compared once with the best simpler model on locked later
> days, 5 seeds, with a shuffled-links control on 3 seeds. The two are reported separately. **A win, draw or loss
> passes if the plan was fixed first and the result is published with its run ID.** An unfixed leak, a test
> opened twice or a missing control does not pass. **Add to resume**

**Changed on 26 December 2026,** before any shuffled score: the control has 3 seeds, not 5. The gate had said "5 seeds, with
a shuffled-links control".

**Why.** The first gate asked for a graph model on both datasets. We agreed not to train one on RBIH,
because real links did no better than shuffled ones there. The new wording rewards an honest answer, not a
winning one.

Three other lines in SPEC were out of date and have been corrected: Kaggle's page does mention the last-days
problem (section 7), the graph network isn't tested on RBIH (section 7), and its design is fixed in this plan
instead of being built up from GraphSAGE (section 5).

## 8. Steps, stopping after each

1. Download the one file and run check A. No labels. **Done.**
2. Split, lock the test days, run check B on training days. **Done. You decide on flagged columns.**
3. Models 1-3 on validation. **Done.** The model to beat is boosted trees with link features: PR-AUC 0.545
   (0.461 to 0.619) on validation, run `amlworld-simple-20261224T153556Z-da66881`. See `docs/reports/amlworld-validation.md`.
4. Install PyTorch 2.15 and PyTorch Geometric. Build the network, test that it can't see later payments,
   and time a short run.
5. Train with real and shuffled links. Report validation. **Done.**
6. Freeze everything, rehearse on validation, commit the final plan. **Done. You approve opening the test.**
7. Open once, report, update SPEC, README and the M1 gate. **Done.**

Tests written first include: the two time tests above, changing labels changes no input, shuffling keeps every account's counts, and the loader refuses the locked days.

## 9. The final test: the plan to approve

Everything here is fixed before the test days are opened. Nothing in it may change afterwards.

**What is frozen.** Run `amlworld-final-models-20261226T035051Z-33832c4` holds a hash of every file, and the test stops if one has changed.

| Model | Seeds | Role |
|---|---|---|
| Graph network, real links, width 40, learning rate 0.002 | 5 | The model being tested |
| Boosted trees with link features, depth 8, learning rate 0.05 | 5 | The model to beat |
| Graph network, shuffled links | 3 | The control, for the second sentence only |

No model is trained again on validation days. All of them learned from 1-6 September only.

**What decides it.** PR-AUC of the network minus PR-AUC of the trees on all 862,792 payments of 9-10 September, with the
95% interval and the win, draw and loss sentences in section 6. The code writes the sentences, so I can't reword them.

**What happens, in order**

1. You approve. I change the status line at the top of this file to the approved wording, and commit it.
2. `uv run python -m muleit.models.amlworld_final open --frozen amlworld-final-models-20261226T035051Z-33832c4`
3. It refuses to start unless the status line is approved, everything is committed and the days were never opened.
4. It scores every payment with all 13 models, without labels, and saves the scores. It also scores some validation payments
   again, and stops if adding the new days changed them by more than 0.0001.
5. Only then does it open the labels, once. The opening is logged first, and the labels are saved straight after.
6. It saves the run, whatever the result. I publish it with its run ID.

**If it crashes**

| When | What happens |
|---|---|
| Before the labels are opened | The test is not used up. Finished scores are kept and it carries on. A bug may be fixed only with a failing test, and the report says so |
| After the labels are opened | No model is scored or trained again. The result is worked out from the saved scores and labels, and the report says so |

**Earlier days as history.** Test payments can use all earlier payments, including validation days and earlier minutes of the
test days, but never a label. F1 uses the thresholds chosen on validation.

**Limits to report with the result**

- The data is synthetic and covers two test days. It says nothing about real banks.
- Many accounts appear in both training and test, so this tests later days, not new customers.
- The network's settings were at the edge of the ranges tried, and it used fewer neighbours than the published version.
- The control has 3 seeds, and its settings were chosen for real links.
- **On the test days, the shuffle keeps activity only roughly.** A pair met earlier keeps its false receiver, so if it pays
  again, those payments go to an account that may be busier or quieter than the real one. I tried this by adding 7-8 September
  to 1-6 September, in a quick check of shuffle 1, not saved as a run. About 3% of the added payments no longer balanced out,
  and about 18% of the accounts paid on those days received a different number than in reality. In training and
  validation the numbers match exactly. This could make real minus shuffled look slightly larger on the test. It doesn't touch the
  deciding number. (Added after the test: this check is now saved as run `amlworld-after-test-20261226T073129Z-1e6a37d`. It gives 3.0% and 18% for all 3 shuffles.)
- After this there is no retuning, second network or other file set.

### Rehearsal on validation

Run `amlworld-test-rehearsal-20261226T035127Z-e7df325`, using run `amlworld-final-models-20261226T035051Z-33832c4`. The same code as the real test, on 7-8 September.

| Check | Result |
|---|---|
| All 13 models scored again from the frozen files | Every payment checked got exactly its earlier score |
| Averages, intervals and differences | The same as run `amlworld-shuffled-seeds-20261225T191445Z-86be44e`, to every digit |
| Joining later days to earlier ones | The trees' scores don't change at all |
| Time | About 1 hour 45 minutes |

The code wrote these two sentences, about validation only:

> On synthetic AMLworld data, we could not show that our graph network was better or worse than boosted trees with links:
> difference -0.011 (-0.034 to 0.011). We recommend the simpler model.
>
> It used which accounts were joined: when similar pairs of accounts swapped partners, it scored lower by 0.152 (0.112
> to 0.203), 3 shuffles.

| Validation, decides nothing | Network | Trees with links | Shuffled links |
|---|---|---|---|
| PR-AUC, 7 September | 0.548 | 0.552 | 0.392 |
| PR-AUC, 8 September | 0.522 | 0.539 | 0.374 |
| Average F1, thresholds chosen on these same days | 0.566 | 0.574 | 0.419 |
| Laundering in the top 100 | 97.2 | 99.8 | 95.7 |
| Laundering in the top 1,000 | 537.8 | 550.2 | 408.0 |

**Not rehearsed:** opening the real labels, and running the networks on days they have never scored. Tests cover both with
made-up payments. The real test has more payments than the rehearsal, so it may take longer.

### Result: a loss

Run `amlworld-final-test-20261226T055455Z-367b567`, from the plan as committed in `367b567`. Network minus trees: **-0.049 (-0.075 to -0.024)**. Real minus
shuffled links: 0.152 (0.110 to 0.198). The full result is in `docs/reports/amlworld-final-test.md`.

## Sources

1. Altman et al., NeurIPS 2023: https://arxiv.org/abs/2306.16424
2. Egressy et al., AAAI 2024: https://arxiv.org/abs/2306.11586, code: https://github.com/IBM/Multi-GNN
3. Uddin, 2026 preprint: https://arxiv.org/abs/2605.18913
4. Biswas, 2026, under review; I read its README only:
   https://github.com/BiswasApurbo/leakage-controlled-graph-fraud-evaluation
5. Dataset page: https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml
6. Licence: https://cdla.dev/sharing-1-0/
