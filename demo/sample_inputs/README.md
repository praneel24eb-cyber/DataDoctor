# Sample inputs for the live "audit your own file" demo

Two files with the same 1,500 AG News training rows, in two formats a user might bring:

| File | Format |
|---|---|
| `ag_news_sample.csv` | CSV with `text` and `label` columns (label names: World, Sports, Business, Sci/Tech) |
| `ag_news_sample_fasttext.txt` | fastText format, one row per line: `__label__<name> <text>` |

**8% of the labels (120 rows) were deliberately replaced with a different class**, with a fixed seed, so the audit has
something to find. The true labels are not stored in either file; the audit treats them as a normal Real-Use input
(no ground truth), which is the point of the live part of the demo.

Regenerate (reads the local AG News copy, offline): `python scripts/make_sample_inputs.py`.
