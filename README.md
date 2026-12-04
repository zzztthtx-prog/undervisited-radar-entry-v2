# Undervisited Radar

Ranks the Roblox games under 25,000 visits most likely to pass 100,000
visits within 30 days. Entry for the make.fun bounty
`u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4` ($500, 15 places).

## Run

```sh
python3 main.py                 # reads /input/<id>.in, writes /output/<id>.out
python3 main.py in.json out.json
cat snapshot.json | python3 main.py -   # stdin -> stdout
```

Pure Python 3 standard library, deterministic, ~0.1s per snapshot
(2s cap), no network.

## Method

- **Hard filter:** only games with `visits < 25,000` released at most
  59 days ago can be picked.
- **14 robust features** per game: spike-resistant recent level
  (median of the last 3 days), Theil–Sen log-slopes (full / late /
  early windows), day-over-day spread, log spike ratio, favorites
  share, average session length, two 30-day projection margins
  (late-slope midpoint and full-slope integral), log visits, log age,
  recent-visit share and the recent growth ratio.
- **Scorer:** an ensemble of two logistic regressions fitted on the
  12 public practice snapshots (1,453 eligible games, 68 breakouts).
  Each fit was retrained with hard-negative emphasis — the negatives
  the first fit ranked in a snapshot's top 10 were upweighted ×4 and
  the model refit — and the entry averages the two fits'
  probabilities. Picks are the games at probability ≥ 0.12, best
  first, at most 10.
- **Week gate:** if the whole platform's daily-visit total is flat or
  falling (Theil–Sen drift of the log totals < 0.005), the week is
  treated as a no-breakout week and the answer is an empty list.

## Dev results (public examples, kit checker agrees)

| case | kind | breakouts | score | bar | result |
|------|------|-----------|-------|-----|--------|
| ex1  | example | 1 | 1.0000 | 1.0 | pass (4 pts) |
| p01  | quiet   | 2 | 0.1681 | 0.4 | fail |
| p02  | quiet   | 2 | 0.6131 | 0.4 | pass |
| p03  | quiet   | 3 | 0.7654 | 0.4 | pass |
| p04  | normal  | 5 | 0.5531 | 0.4 | pass |
| p05  | normal  | 4 | 0.6367 | 0.4 | pass |
| p06  | normal  | 7 | 0.5135 | 0.4 | pass |
| p07  | viral   | 15 | 0.4789 | 0.4 | pass |
| p08  | viral   | 14 | 0.7728 | 0.4 | pass |
| p09  | viral   | 16 | 0.7792 | 0.4 | pass |
| p10  | none    | 0 | 1.0000 | 1.0 | pass |
| p11  | none    | 0 | 1.0000 | 1.0 | pass |
| p12  | none    | 0 | 1.0000 | 1.0 | pass |

**Dev total: 92/100.** The one failure is p01, a quiet week whose two
breakouts are a 3-day-old launch already fading in its last three days
and a high-visits game the model ranks just outside the paying ranks;
every earlier iteration of this entry missed it too.

Build trajectory, each step re-scored on the dev pack and validated
leave-one-snapshot-out (LOSO): a plain single fit scored 76
(LOSO 8/12, mean 0.581); hard-negative retraining brought it to 92
(LOSO 9/12, mean 0.586); the two-fit ensemble kept 92 with thicker
margins (LOSO 9/12, mean 0.610 — per-case LOSO: p01 0.131, p02 0.613,
p03 0.441, p04 0.342, p05 0.637, p06 0.316, p07 0.464, p08 0.703,
p09 0.668, p10–p12 1.000).

## License

MIT — see `LICENSE`.
