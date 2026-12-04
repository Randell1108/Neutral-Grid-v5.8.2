# Terminal Execution/Equity Certificate Specification — v1.0 (frozen)

**Status:** frozen specification; no implementation or deployment authorization.
**Date:** 2026-11-14
**Scope:** one live deployment from admission to terminal close.
**Non-goals:** strategy quality, causality, profitability, stationarity, model promotion, or production authority. A certificate proves only that the recorded execution and equity are internally consistent and source-bound.

## 1. Why this is separate from the existing terminal observation

`src/neutralgrid/live/decision/terminal_outcomes.py` records a source-bound **reported UI PnL** with `measurement_basis="terminal_reported_ui_pnl_not_verified_equity"`, `training_eligible=False`, `promotion_eligible=False`, and `influence_enabled=False`. It is useful as a display/evidence artifact but is not an execution or equity certificate.

This specification defines a different object: a certificate backed by exchange order/fill records, fee/funding records, equity snapshots, and a terminal reconciliation. It must never be populated from UI PnL alone.

## 2. Definitions

- **Deployment:** one candidate admitted to a live pilot with a frozen manifest (candidate ID, symbol, strategy ID, capital, leverage, grid contract, payload hash, operator approval).
- **Execution evidence:** exchange order and fill records for the deployment, including order IDs, client IDs, timestamps, side, quantity, price, fee, fee asset, maker/taker, and terminal order status.
- **Equity evidence:** timestamped account/position snapshots showing wallet balance, margin, unrealized/realized PnL, mark price, and the valuation source.
- **Terminal state:** flat position, zero open orders, terminal equity snapshot, and exchange-confirmed close time.
- **Certificate:** an immutable, hashed record binding the deployment, evidence set, reconciliation, verifier attestation, and eligibility flags.

## 3. Required evidence envelope

Every certificate must reference, at minimum:

1. **Frozen deployment manifest** — candidate/deployment identity, symbol, strategy ID, capital, leverage, grid bounds/count, execution contract version, payload hash, approval reference.
2. **Exchange order ledger** — all orders for the deployment window, with terminal status.
3. **Exchange fill ledger** — all fills, including fees and fee asset; no aggregate-only substitution when per-fill data is required for reconciliation.
4. **Funding ledger** — funding timestamps, rates, and payments within the window.
5. **Equity/position snapshots** — at least start, periodic, and terminal; each with timestamp, source endpoint/receipt, and valuation basis (mark vs last, explicitly recorded).
6. **Terminal snapshot** — flat position, zero open orders, wallet/equity balance, close time.
7. **Reconciliation inputs** — exchange statement/export hashes, API response hashes, and any external cash-flow records.
8. **Independence evidence** — verifier identity/version and an attestation that the verifier is independent of the execution operator.

Each evidence item must include a source locator, SHA-256, retrieval time, and source type. Secrets and account credentials are excluded; account identity is represented by a salted/hashed reference.

## 4. Certificate schema (v1)

```json
{
  "schema_version": "neutralgrid_execution_equity_certificate_v1",
  "certificate_id": "uuid",
  "created_at_utc": "ISO-8601",
  "certification_status": "draft|verified|rejected",
  "deployment": {
    "deployment_id": "string",
    "candidate_id": "string",
    "strategy_id": "string",
    "symbol": "string",
    "manifest_sha256": "hex",
    "payload_sha256": "hex",
    "capital_usdt": "decimal-string",
    "leverage": "decimal-string",
    "grid_contract_version": "string"
  },
  "account": {
    "exchange": "string",
    "account_ref_sha256": "hex"
  },
  "window": {
    "start_utc": "ISO-8601",
    "end_utc": "ISO-8601"
  },
  "execution": {
    "order_count": 0,
    "fill_count": 0,
    "orders": [],
    "fills": [],
    "fees_usdt": "decimal-string",
    "funding_usdt": "decimal-string"
  },
  "equity": {
    "start_equity_usdt": "decimal-string",
    "end_equity_usdt": "decimal-string",
    "realized_pnl_usdt": "decimal-string",
    "unrealized_at_terminal_usdt": "0",
    "max_drawdown_usdt": "decimal-string",
    "snapshot_count": 0
  },
  "terminal": {
    "position_flat": true,
    "open_orders": 0,
    "terminal_at_utc": "ISO-8601"
  },
  "reconciliation": {
    "status": "pass|fail|unresolved",
    "pnl_conservation_residual_usdt": "decimal-string",
    "equity_residual_usdt": "decimal-string",
    "fill_quantity_residual": "decimal-string",
    "tolerances": {
      "absolute_usdt": "decimal-string",
      "relative_bps": "decimal-string"
    },
    "reasons": []
  },
  "evidence": [
    {
      "source_type": "exchange_order|exchange_fill|funding|equity_snapshot|terminal_snapshot|statement",
      "path_or_url": "string",
      "sha256": "hex",
      "retrieved_at_utc": "ISO-8601"
    }
  ],
  "verifier": {
    "name": "string",
    "version": "string",
    "independent": true,
    "attestation_sha256": "hex"
  },
  "eligibility": {
    "training": false,
    "promotion": false,
    "influence": false
  },
  "rejection_reasons": []
}
```

Numeric fields are decimal strings to avoid binary-float ambiguity. `eligibility` remains false until a separate admission/promotion decision consumes a verified certificate.

## 5. Mandatory invariants

A certificate may be `verified` only when all of the following hold:

1. **Source binding** — every numeric outcome is derivable from the referenced evidence hashes; no UI PnL or manually typed total is used as the source.
2. **Identity binding** — deployment, candidate, strategy, symbol, manifest hash, and payload hash match the frozen deployment record exactly.
3. **Fill completeness** — order IDs and fill IDs are unique; each order's filled quantity equals the sum of its fills; no unexplained gaps; timestamps are in a canonical order.
4. **Terminal flatness** — position is flat, open orders are zero, and the terminal snapshot is exchange-confirmed.
5. **Equity conservation** — terminal equity reconciles to start equity plus realized PnL plus funding received minus fees paid plus net external cash flow, within the declared tolerances: end_equity = start_equity + realized_pnl + funding_received - fees_paid + net_external_cash_flow. Sign conventions must be declared explicitly in the certificate; negative funding and negative net cash flow are allowed when evidenced.
6. **Valuation provenance** — every equity snapshot records mark vs last price and the source; mixed valuation bases are flagged, not silently combined.
7. **No unexplained transfers** — deposits/withdrawals during the window are either absent or explicitly recorded and reconciled.
8. **Hash and immutability** — every evidence item matches its SHA-256; the certificate is append-only and corrections create a new version.
9. **Independent attestation** — the verifier is independent of the execution operator and its attestation hash is present.

## 6. Acceptance, rejection, and unresolved disposition

| Condition | Disposition |
|---|---|
| All evidence present; reconciliation within tolerance; terminal flat; verifier attestation | `verified` |
| Missing order/fill/funding/equity evidence | `rejected` |
| Conflicting duplicate IDs or conflicting payloads for the same ID | `rejected` |
| Hash mismatch or evidence changed during read | `rejected` |
| Open position or open orders at terminal | `rejected` |
| Unexplained cash transfer | `rejected` |
| Equity reconciliation outside tolerance | `rejected` |
| Exchange/API outage prevents a required observation | `unresolved` (not verified, not zero) |
| Complete evidence of a loss or liquidation | may be `verified` as a loss; certification is not a profitability claim |

A rejected/unresolved certificate must not be converted into a zero label or a positive label.

## 7. Lifecycle

1. **Freeze** the deployment manifest before the first order; record its hash.
2. **Capture** order/fill/funding events and equity snapshots throughout the deployment. Snapshot cadence must be declared in the manifest; no cadence is assumed by this specification.
3. **Terminal capture** — confirm flat position, zero open orders, and terminal equity.
4. **Reconcile** against exchange statements and the conservation identity.
5. **Independent review** — verifier checks evidence hashes, identity, conservation, and terminal state.
6. **Publish** the certificate and an index entry; retain the raw evidence immutably.
7. **Consume** the certificate only through a separate, explicit admission/promotion decision.

Corrections create a new certificate version; the prior version and raw evidence remain.

## 8. Storage and indexing

- Store under `Live/<ingestion-date>/<symbol>/execution_certificates/<deployment_id>/` with the certificate and its evidence manifest.
- The existing `Live/<date>/<symbol>/terminal_outcomes/` UI observation remains separate and is not relabeled as a certificate.
- Maintain an append-only index mapping `certificate_id` → certificate hash, deployment ID, status, and evidence hashes.
- Never overwrite a verified certificate; corrections are new files with a `supersedes` reference.

## 9. Roles

- **Operator:** freezes the deployment manifest and approves the pilot.
- **Executor:** runs the deployment and captures exchange evidence.
- **Verifier:** independently reconciles and attests; must not be the executor.
- **Certificate custodian:** maintains the immutable store/index.

## 10. Implementation boundary

This document is a frozen specification only. No code currently implements it. `terminal_outcomes.py` remains UI-PnL evidence with all eligibility flags false. Any implementation must:

- add a new certificate module/schema rather than mutating the UI observation;
- fail closed on missing/conflicting evidence;
- preserve raw evidence and hashes;
- keep `training/promotion/influence` false until a separate policy decision.

## 11. Freeze and change control

- Version: **v1.0**, frozen 2026-11-14.
- Any change to required fields, invariants, acceptance rules, or disposition semantics requires a new major version and an audit entry.
- This specification authorizes no live deployment, no model promotion, and no production-readiness claim.
