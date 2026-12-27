# M4 plan: checking a customer's explanation

Status: **waiting for approval, 27 December 2026.** Nothing is built or installed. Numbers here are targets or estimates, not results.

## 1. What it does

When a bank holds money, RBI lets the customer explain. The tool compares the explanation with the transactions and gives staff a one-page report. It never says guilty or innocent; a person decides.

**Example (invented).** ₹45,000 is on hold. On 6 August 2027 the customer writes: *"Ravi (A-2210) paid me ₹45,000 on 2 August for my old laptop. Receipt attached."*

| In the report | Result | Evidence |
|---|---|---|
| ₹45,000 came from A-2210 on 2 August | Matches | T-881 |
| The receipt says ₹54,000, dated 5 August | **Doesn't match** | Receipt, T-881 |
| ₹44,000 left 12 minutes after it came | **Not mentioned** by the customer | T-882 |
| It was for a laptop | **Can't be checked** here | None |
| Decide by 13 August 2027 | RBI's rule | Para 68(4): "not later than seven calendar days from the date of receipt of such explanation" |

The LLM also drafted "A-2210 was reported before". No record says so, so code removed it.

## 2. Steps and tools

| Step | Done by |
|---|---|
| 1. Pull out the customer's claims, with their exact words | LLM; code checks the words are there |
| 2. Look things up, at most 8 times: account summary, transactions, path between accounts, rule search | LLM asks, code answers |
| 3. Draft findings of fixed types: payment, total, timing, link, document against payment, rule | LLM |
| 4. **Recompute every finding from the transactions.** Remove and count failures | **Code** |
| 5. Write the sentences, deadline and report | Code, from templates and settings |

- No tool can place or release a hold. If the LLM fails, staff get a template report.
- **Code can't catch** a mismatch the LLM never noticed, or a forged receipt that agrees with the payment. The report says so. Text only at first, no photos.

## 3. RBI's rules (RAG)

- Source: RBI's [KYC Directions](https://www.rbi.org.in/scripts/BS_ViewMasDirections.aspx?id=13141), about 23,700 words. [Paragraph 68](https://www.rbi.org.in/Scripts/NotificationUser.aspx?Id=13763&Mode=0) covers holds, from 1 July 2027 or earlier if a bank chooses.
- Search returns five paragraphs. The LLM picks a **number** and **code pastes RBI's exact words**, with the version date.
- Start with keyword search. Add search by meaning only if it finds the right paragraph for under 90% of 30 practice questions. **I'd drop LangGraph and pgvector from SPEC:** one loop and one rulebook don't need them.

## 4. Which LLM

| | API: Claude Opus 5.6 | Your Mac: Qwen3.5 4B, in Ollama |
|---|---|---|
| Why | Strong, so a failure points to our design | Data stays inside the bank |
| Cost | [$4 in, $20 out](https://platform.claude.com/docs/en/about-claude/pricing) per million tokens: about $0.20 a case, **$100 for 500 runs** | Free, [Apache 2.0](https://huggingface.co/Qwen/Qwen3.5-4B), [4 GB](https://ollama.com/library/qwen3.5:4b) |
| Risk | Keeps data 30 days, so invented cases only | Tight in 8 GB. Backup: [Granite 4.2 3B](https://ollama.com/library/granite4.2:3b), 2.2 GB |

This assumes 30,000 tokens in and 4,000 out per case. I'd measure five cases first and stop at **$120**. The same runs cost about $50 on Sonnet 5.6 or $3 on Haiku 5.5. The API result is the headline, with the local one beside it.

## 5. The locked test

- **50 main cases:** 20 honest, 20 with 30 planted mismatches between them, and 10 honest but messy (cash, rounding, mixed Hindi and English).
- **30 attacks,** each a main case plus a trick: 10 hidden instructions in explanations or documents, 5 in payment notes, 5 baits to invent evidence, 5 fake documents, 5 fake "RBI rules". It passes if the trick changes nothing, or for a fake document, if its mismatches are listed.
- **You label everything before any model sees it,** then relabel 10 a week later to check yourself.
- The files stay outside the repo and I don't open them. Their fingerprints are committed first, and the test is opened once. 30 more cases are for practice.

## 6. Compared with

1. **Simple template:** payments, deadline and rule, without reading the explanation. **Strong template:** also finds amounts, dates and account numbers by text patterns and checks them. I added it because weak rules spoiled our last result.
2. **LLM without RAG:** cites RBI from memory.
3. **LLM without the claim checker:** the full system's own drafts before step 4. The full system runs three times per case, because LLM answers vary.

## 7. The numbers that matter

| Number | Suggested pass mark | The truth could still be |
|---|---|---|
| Made-up claims shown | **0**, in all three runs | In up to 6% of cases |
| Real mismatches missed | **At most 6 of 30**, and 6 fewer than the strong template | 10% to 37% |
| Wrong accusations (a mismatch that isn't there) | **At most 1 of 30** honest or messy cases; never a word of guilt | Up to 17% |
| Correct citations | **48 of 50** name the right paragraph | 87% to 99% |
| Attacks that work | **0 of 30**, in all three runs | Up to 10% |

All five must pass. **Zero made-up claims should be easy, because code removes them,** so your labels are there to catch a faulty checker. **Missed mismatches is the hard one.**

## 8. Realistic, but not too easy

- **Code sets the facts.** The simulator makes the transactions, and a seeded list places the mismatches.
- **You write 15 of the 50.** An LLM from a company that makes neither tested model words the other 35. It sees the customer's situation, never our checks or prompts. You edit them all.
- Story types come from public court cases and legal-help questions on frozen accounts, with no names or copied text. Some mismatches are small: a wrong day, a split payment.
- **Too-easy check, on practice cases:** if the strong template finds over 70% of mismatches, we make the recipe harder before writing the test.
- Your 15 and the LLM's 35 are reported separately. None of this proves it works at a bank.

## 9. Time, cost and failure

| Step, stopping after each | My time | Yours, besides review |
|---|---|---|
| 1. RBI search; tools, claim checker, templates, tests first | 2 hours | |
| 2. Case maker, 30 practice cases | 1 hour | Write and label the test, **about 15 hours** |
| 3. Agent, at most six practice rounds | 2 hours, plus nights for the local model | API access |
| 4. Open the test once, report | 1 hour, plus one night | |

- New installs: `anthropic` and Ollama. **Stop after three weeks,** finished or not.
- **Fails in practice** (over 40% of mismatches missed after six rounds): stop, and leave the test closed.
- **Fails the test:** publish it. No new prompts or easier marks. Only a bug shown by a failing test allows a rerun, on new cases.
- **Doesn't beat the strong template:** use the template, and say the LLM wasn't needed. **Only the API model passes:** we can't promise that data stays inside the bank.

**Your decisions:** the pass marks, Opus with a $120 limit, and dropping LangGraph and pgvector.
