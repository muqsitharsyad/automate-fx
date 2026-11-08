# Per-Signal AI Review Operator Configuration

## Overview
The per-signal AI review gate is an optional, bounded pre-order sanity check for MT5 execution candidates.
It runs strictly after deterministic qualification checks (`_should_send_signal`) have passed, and immediately before broker dispatch.

Authority is strictly limited to accept/reject (`APPROVE` / `VETO`).
The reviewer has no capability to modify pair, side, entry price, position size, stop loss, take profit, confidence, or any order parameters.

## Configuration Options

Add or adjust the following variables in `.env` (or environment variables):

```env
# Mode: OFF (default), SHADOW, or REQUIRED
# OFF: Review disabled completely; zero overhead, preserves existing behavior.
# SHADOW: Runs review asynchronously, records advice/verdict in signal history, never blocks order.
# REQUIRED: Strict gate. Entry permitted ONLY if fresh, valid APPROVE received; fails closed on VETO, timeout, malformed JSON, duplicate keys, extra keys, or network error.
SIGNAL_AI_REVIEW_MODE=OFF

# Provider endpoint (OpenAI-compatible /chat/completions).
# Falls back to AI_SUPERVISOR_API_URL if left empty.
SIGNAL_AI_REVIEW_API_URL=https://openrouter.ai/api/v1

# Bearer API Key.
# Falls back to AI_SUPERVISOR_API_KEY if left empty.
SIGNAL_AI_REVIEW_API_KEY=your-api-key-here

# Model ID.
# Falls back to AI_SUPERVISOR_MODEL if left empty; fails closed if neither is configured.
SIGNAL_AI_REVIEW_MODEL=

# Total wall-clock timeout in seconds (bounded 1.0 to 30.0s).
SIGNAL_AI_REVIEW_TIMEOUT_SECONDS=10.0

# Maximum concurrent in-flight review requests (bounded 1 to 5).
SIGNAL_AI_REVIEW_MAX_CONCURRENCY=2

# Approval cache TTL in seconds (bounded 10 to 600s).
# Approvals expire after TTL or signal.valid_until, whichever is earlier.
SIGNAL_AI_REVIEW_CACHE_TTL_SECONDS=180

# Maximum in-memory cache entries before FIFO eviction (bounded 10 to 1000).
SIGNAL_AI_REVIEW_MAX_CACHE_ENTRIES=100
```

## Security & Reliability Invariants
1. **Never Fails Open in REQUIRED Mode**:
   Any transport error, timeout, HTTP non-200, oversized response (>4KB), duplicate keys, non-finite values (NaN/Inf), extra payload keys, unavailable broker identity, or unknown quote strictly abstains and prevents trade execution with machine-readable reasons (`ai_veto`, `ai_review_failed`, `ai_review_timeout`, `invalid_signal_payload`, `unknown_quote`, `unknown_positions`, `broker_identity_unavailable`, `account_switched`).
2. **Candidate Setup Advisory Contract (No Invented Exact-Order Guarantee)**:
   The AI review evaluates the candidate signal parameters (`entry_price`, `stop_loss`, `take_profit`, `position_size`, indicators, and market context). The review verdict is an advisory gate on the candidate setup, NOT a guarantee of the broker's exact final execution parameters. Live MT5 order execution (`execute_signal`) authoritatively normalizes lots to broker steps, caps volume for available margin, shifts SL/TP for entry deviations, and adjusts stops to satisfy broker minimum stop distance (`_validate_stops`). The candidate snapshot hash verifies that the signal parameters were not mutated during the review call, while downstream execution retains authoritative broker protections.
3. **Immutable Snapshot & Payload Hashing**:
   Candidate execution fields (`pair`, `timeframe`, `side`, `entry_price`, `stop_loss`, `take_profit`, `position_size`, `risk_reward_ratio`, `signal_id`, `account_scope`) are hashed via SHA-256 before await and recomputed after await. Any price movement or mutation invalidates cached verdicts and blocks execution (`signal_mutated`).
4. **Deterministic Precedence**:
   Below-quality signals (confidence below threshold, bad market health, session closed, cooldown) fail upstream in `_should_send_signal` and never reach the LLM.
5. **Authoritative Boundary Revalidation**:
   After async await, broker boundary rechecks verify:
   - Real broker identity and account scope (`login`, `server`) from live terminal
   - Signal expiry sharing project clock contract (`_is_expired`)
   - Read-only quote availability and stop breach check
   - Existing position anti-hedging & duplication race check
   - Max open positions limit
   - Max daily risk percentage limit
   - Daily loss stop limit
6. **Position Management Isolation**:
   `_position_monitoring_loop` (breakeven, trailing stops, partial closures) is completely unaffected by signal review.
7. **No Secret Logging**:
   Authorization headers and API keys are never logged in output, exception traces, or error files.
