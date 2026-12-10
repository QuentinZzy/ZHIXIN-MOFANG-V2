# Topic05 V1.0 | Relative-value research workflow (review candidate)

This is a proposed independent research module, not an approved public release. It contains generic EOD CSV aggregation and sequential research replay, along with small anonymized aggregate tables. No raw trade data, security identifiers, issuer case notes, portfolio records, internal workbooks, data fingerprints, or private reports are included. The method identifies evidence, not executable trades or signals. Use only legally authorized input data. All per-security outputs are private. The three windows are retrospective divisions of one episode; diagnostics are not a predictive model.

Run locally with Python 3.10+, pandas and numpy:
```
python replay.py --data PRIVATE_DATA --mode daily --as-of YYYY-MM-DD --out PRIVATE_NEW_OUTPUT
```
Optional `--baseline-start` and `--baseline-end` must be historical and known before observation date; `--watchlist` is an optional manually curated scenario list (`code,entry_date,plan_days`), `--prior-candidates` contains strictly earlier `date,code`. Do not upload input or output. A/B/N/C are diagnostic price evidence; no composite score or orders. TKN/GVN are historical trade-direction proxies, not executable BID/OFR. Reference from earlier actual same-bond observations only, missing remains unknown. Price BP = duration × yield BP first-order relative dirty-price proxy, not exact return. Entry price conditions require fixed conservative reference, separate stress and immediate MTM budget; actual credit, cash flows, quotes, funding and size independently verified. Exit and swap economics use same current gross funding, same remaining horizon, incremental fees only. No trade confirmation, PnL backtest, win rate or ranking.

The aggregate files show descriptive replay coverage and R05 swap condition intersections; no denominator represents a trade success rate. Public release requires user and compliance approval; no remote action has been taken by this package.

## Optional daily operations layer (review only)
After the `replay.py --mode daily` command completes, use the same date and output directory:
```
python daily_ops.py --data PRIVATE_DATA --as-of YYYY-MM-DD --out PRIVATE_NEW_OUTPUT --prior-candidates PRIVATE_PREVIOUS_STATE
```
A first run may omit the prior state or use a historical date/code ledger. Thereafter use the prior effective data day's `candidate_state.csv` (including closed cases); pass the same file to replay.py `--prior-candidates` for consistent first discovery. Review templates are empty schemas. `--market-review`, `--funding-review` and `--candidate-review` accept only current-date manual review inputs; market stage remains unclassified without manual review, current approval is not inferred from a prior approval, and unresolved documented failures persist. No new price means unknown. Manual close/reopen is not a trading action. Work categories are research tasks, not a composite score or ordering. Confirmed uncommitted funds exclude expected unsettled receipts; positive balance is not position approval. All resulting files are private and must not be uploaded. Actual quotes, credit, settlement, amounts, and execution require independent approval. This is an operational layer, not a predictive model; no real security identifiers or manual review records included.
