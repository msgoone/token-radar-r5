# Token Radar R5 — 198 pre-token protocols, value × odds, Brier 0.188, AUC 0.785 held-out twice

[![make.fun](https://make.fun/badge/token-radar-01.svg)](https://make.fun/c/token-radar-01?utm_source=badge&utm_medium=readme)
[![rank](https://make.fun/badge/token-radar-01/msgoone/token-radar-r5/rank.svg)](https://make.fun/c/token-radar-01/leaderboard?utm_source=badge&utm_medium=readme)
[![reward](https://make.fun/badge/token-radar-01/msgoone/token-radar-r5/reward.svg)](https://make.fun/c/token-radar-01/leaderboard?utm_source=badge&utm_medium=readme)

Expected value = value-if-launched × launch odds, both halves fitted on the
snapshot and tested held-out twice (two seeds of stratified 5-fold CV,
recomputed at run time; peer rates refit inside each training fold — no
leakage).

- **Value**: Huber-robust size curve `log10(mcap) = 3.10 + 0.51·log10(TVL)`
  on the 128 protocols with a positive market cap. Held-out MAE 0.70 log10
  vs 0.78 for the flat median mcap/TVL ratio.
- **Odds**: ridge logistic regression over all 758 protocols — size, age and
  age-missing, damped 7d change, smoothed category peer rate, wrapped /
  versioned / exchange name flags, Ethereum presence, size×age. Every term
  kept only because it helped held-out (ablation-checked).
- **Validation**: held-out Brier 0.188, AUC 0.785, averaged over two CV seeds.
- **Uncertainty**: 200 bootstrap refits of both halves give every row an 80%
  rank range.
- **Scope**: 198 eligible pre-token protocols (watchlist rules at every size,
  all 40 watchlist covered); 416 token-live protocols set aside.

Dashboard: sortable board with value / odds / expected decomposition, search,
category and min-odds filters, watchlist toggle, detail panel with the
decomposition and a 5-step farm plan (explicit Cost/Time per step), method
footer. Run: `MAKEFUN_OUTPUT_DIR=out node main.ts --input <snapshot.json>`.
