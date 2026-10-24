# Causal forward comparison — engineering delivery

## Protocol

`forward_common_range_v1` compares genuinely observed rules-only, ML-only and agreement-only hybrid directions. It does not replay newer artifacts over historical decisions. Existing historical comparison retains its strict timing contract; existing agreeing-rules-level outcomes remain a separate series.

Every common observation stores actual inference availability, source close and artifact identity in account-scoped storage. All modes use the same earliest non-straddling future bar open, source-only mean high-low range over the last 20 bars as stop distance, twice that distance as target and ten future bars as maximum holding horizon. These standardized levels intentionally differ from production setup-specific levels. Shared `ShadowOutcomeEngine` applies conservative stop-first touches, fixed levels, actual future-open fills, configured spread plus two slippages and mark-to-market timeout. Commission/swap are unmeasured.

Missing rules/ML is unavailable, never abstention. A known neutral/no-setup/agreement failure is zero exposure; pending/unavailable outcomes remain null. Mode means use only the actual common intersection whose three outcomes are known. Cohorts overlap: means are hypothetical decision outcomes, not portfolio returns, broker P&L, calibrated probabilities or independent samples. Rejected/stale model observations retain their research-only status.

The existing research worker captures the new series; no service, dependency, training dispatch, broker order, risk change or promotion is introduced. Public reports expose `rows[].latest.ml_shadow.forward_comparison`; account IDs stay in scoped storage. Restart restores journals/outcomes. Pending journals cannot be evicted. Single writer is required; interrupted engine writes can leave orphan outcomes which the journal excludes. No cross-file transaction is claimed. Historical retained observations are not backfilled.

## Cloud reconciliation

The working branch was still `b42cca8`, but remote `main` had already reached `c9774163bd441f9a2ee7e9a5614978a4218e0c03`. All 21 remote pipeline paths matched the current worktree after CRLF normalization, including trainer SHA-256 `ecc083ccaa92ea99d7788ed3f2fdfe3483bdb93d71a41d9dbccca82717a8b4bf`. Do not republish or rewind these existing commits.

Workflow only has Saturday 00:00 UTC schedule and explicit dispatch, no push trigger. Existing run `39979565150` succeeded at that exact source revision; this task did not dispatch it. Release asset `669761901`, SHA-256 `b7220d8d26ea6eedcb32a5485acb968ae87cddc24bffa4407c186602ee7e4c6e`, was downloaded and checked. All 100 model artifacts contained real persisted funnels; every first-blocker/trade denominator and reached/evaluated/pass/reject denominator reconciled. This proves funnel publication, not strategy qualification.

Durable controller evidence: `D:/Second Brain/AI/Hermes/forex-cloud-readback-20261024.json` and `forex-cloud-funnel-artifact-20261024.json`.

## Validation and operations

TDD reproduced missing forward capture, missing public projection, zero-range crash and pending-cohort eviction. Regression tests cover restart/future-only settlement, shared costs, opposite directions, unknown rules and foreign account isolation. Existing tests cover missing/model-error evidence, malformed source bars, broker-independent execution and legacy outcome behavior.

Full local suite: **675 passed**, one existing joblib physical-core discovery warning, 144.27 seconds. Selected source/dependencies tested in a separate clean worktree atop remote main: **220 passed**. Its complete inherited suite had **251 passed, 1 failed**: unrelated existing ops-insights test expects daily target 5 but remote `app/main.py` returns 250 under clean default configuration; that file is outside this release and was not swept into the commit. No independent second-agent review was available.

Full suite is run with Telegram environment values explicitly empty: the existing notification test otherwise makes a real network connection and timed out in this environment. No production configuration was changed. Deployment must recheck idle training, demo identity, zero positions/orders, no research writer and exact current source manifest; back up only affected sources/manifest and preserve research data, models, history and configuration. Restart only the existing research task. Backend/MT5 stay running. Read back hashes, task/worker identity, health and public report. Forward numerical evidence remains time-gated until genuinely new bars and matching observations exist.
