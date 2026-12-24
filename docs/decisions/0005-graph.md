# 0005: how the graph is built and judged

**Links.** An account is linked to every counterparty it dealt with in the 180 days up to a snapshot
date, the same history every other input sees. Two accounts are linked directly when they share more
counterparties than chance explains. Tests plant payments from the next day and check that nothing
changes.

Rejected: finding groups from the full history, as the locked split does. That is right for keeping
a ring in one set, but as an input it would show the model links that did not exist yet.

**Whose accounts are in it.** Every account in the dataset, as a bank would see it: training,
validation, test and unlabelled ones (counts in `graph-checks-20261224T110327Z-38d2a2d`).

| Used about validation, test and unlabelled accounts | Never used |
|---|---|
| Who they dealt with, how much and how recently, up to the snapshot date | Labels and flag dates |
| Their own inputs worked out from those payments, inside neighbours' averages | Which set they are in |
| | Any payment after the snapshot date |

For the test set that means payments up to 31 December 2024. Its own snapshot is 30 June 2025, and
the inputs for that date have not been built.

**Folds.** A group stays in one fold, so no account is scored by a model trained on its group.

**Control.** Links are shuffled while every account and counterparty keeps its number of links. A
gain that survives the shuffle did not come from who deals with whom.

**Limit.** If GraphSAGE does not beat the best simpler model in cross-validation, the graph model
stops there. Attention and other parts are not added until something wins.

**Tight groups** in reports have five or more accounts. Smaller ones are mostly pairs, and some of
those arise by chance.
