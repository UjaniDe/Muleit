# 0006: Timings from published figures

**Decided 27 December 2026, before any rule or oracle existed, and before measuring the effect of these numbers.**
After this, neither changes again without a better source.

**Why now.** Two guesses decided how much money is left when a victim complains: 10 minutes for a mule to
move money, and 6 hours to complain. Run `m2-case-speed-20261226T185948Z-ec6d70e` showed that most of the
money was gone by then. Both are replaced together, whichever way they push the result.

**Neither source is Indian.** One is British, the other Thai. They are better than guesses, not proof about India.

## Time a mule keeps the money

Source: Westmore and Owen, *Following the Fraud: The Role of Money Mules*, RUSI, July 2025, PDF page 8.
Lloyds Bank data on £7.2 million leaving known mule accounts, 17 June to 11 August 2024. Lloyds funded the research.
https://static.rusi.org/following-the-fraud-the-role-of-money-mules.pdf

| Money gone | RUSI says | Our curve |
|---|---|---|
| Within 15 minutes | nearly 28% | 28% |
| Within an hour | a further 25%, so 53% | 53% |
| After 24 hours | less than 15% remained | 6% remains |

- **Curve:** log-normal, middle 51.2 minutes, width 2.11. It goes through the two exact figures.
- **Rejected: treating "less than 15%" as exactly 15%.** That needs a wider curve that misses the two exact
  figures by about 3 points. It would also leave more money behind after a day, which would make our results look better.
- It applies to every mule, because RUSI doesn't separate the first from the later ones.

## Time until the complaint

Source: Chantarat and others, *The Bangkok Blueprint in Action*, October 2026, printed page 8. Thailand's Central
Fraud Registry, January to August 2025, scams where the victim made the payment. The Bank of Thailand hosts it, but the authors say it
doesn't necessarily give the Bank's views.
https://www.bot.or.th/content/dam/bot/documents/en/finsafeguard/the-bangkok-blueprint-in-action.pdf

The text says victims "typically take 30 hours". The chart marks its middle at 1.4 days, about 34 hours. We use the chart's
whole curve, read from its pixels, so expect errors of a point or two. It passes 49% at 30 hours, so the two roughly agree.

- **Rejected: a log-normal curve with a middle of 30 hours.** It puts 13% of complaints in the first 1.5 hours. The chart
  shows 6.5%. More early complaints would have flattered every result.
- **The chart ends at two weeks, at 81%.** The other 19% complain at two weeks in the simulator. That is an `ASSUMPTION`,
  so that a case can't last for months.

## What had to change with them

RUSI measures how long money stays in an account. One setting was also being used for other waits, so:

- **Trying again after a failed payment** keeps the old guess, 10 minutes, under its own name.
- **"Wait, then move"** now waits, then moves at once. Before, it added the usual delay on top.
- **Shop purchases** each get their own delay from when the money arrived. Before, the delays were added together,
  which would have kept money far longer than RUSI found.

## Thailand's speed, as a separate check

The same Thai paper says money leaves the first mule within a middle time of 2 minutes. That is far faster than RUSI's 51. It is
reported beside the main result and never replaces it. The curve, middle 2 minutes and width 1.84, follows the
chart to within about 4 points. Applying it to every mule, and not only the first, is an `ASSUMPTION`.

## Limits

- **Both sources count money, not cases.** We use them for each case. If large scams are moved or reported at
  different speeds from small ones, that is wrong.
- Both cover fraud that was found. Mules nobody caught may behave differently.
