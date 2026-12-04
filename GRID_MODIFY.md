# GRID_MODIFY.md — Profit-per-grid gate: canonical-winner modification

**Status:** IMPLEMENTED. Baseline commit `abb556f`; the `min_grids` policy is **7** (restored 2026-11-29, superseding the 6-interval variant).
**Date:** 2026-11-29. This version supersedes all earlier versions of this file.
**Parameters:** gate floor `k_cohort = 0.527%`; minimum intervals `n_min = 7`; one gate floor, `k_req = max(k_cohort, micro_net)`.

Scope: modify only the profit-per-grid gate so that its floor and geometry are consistent with the canonical winner cohort. No claim is made about future candidates. Nothing else is changed.

---

## 1. Provenance and baseline configuration

| Input | Path | mtime | Rows | Label |
|---|---|---|---|---|
| Canonical workbook, sheet `General` | `data/new_expired_bots.xlsx` | 2026-11-25T09:59:35 | 890 (890 unique `strategy_id`, 0 duplicate geometry keys) | winners = 102; label rate **11.4607%** (`pnl_pct >= 3` and `duration_hours < 6`) |

Baseline `get_config()` values relevant to this gate (the policy keeps `min_grids` at 7; all other values stay):

| Key | Value |
|---|---|
| `grid.min_grids` | **7** |
| `grid.max_grids` | 175 |
| `grid.max_spacing_pct` | 0.0324 |
| `grid.maker_fee` / `grid.taker_fee` | 0.0002 / 0.0005 |
| `grid.close_fee_mode` | `maker` |
| `grid.profit_grid_min_pct_static_fallback` | 0.59 |

Fee scalar used by the ppg formula: `c = (maker + close_maker)/2 = 0.0002`; round-trip fee `2c = 0.04 pp`.

---

## 2. The gate predicate as implemented

Abridged from `grid/calculator.py:592-628` (ellipses mark elided lines):

```
595:         _ppg_uniform, _, _ = self.calculate_profit_per_grid(
596:             grid_lower, grid_upper, adjusted_num_grids
597:         )
598:         profit_per_grid_pct = _ppg_uniform * 100
601:         min_profit_threshold = min_profit_pct if min_profit_pct is not None else float(cfg.grid.profit_grid_min_pct_static_fallback)
602:         if profit_per_grid_pct < min_profit_threshold:
611:             _c = max(0.0, (float(cfg.grid.maker_fee) + float(_close_fee)) / 2.0)
612:             _cap_r = 1.0 + float(cfg.grid.max_spacing_pct)
613:             _ceiling_pct = ((1.0 - _c) * _cap_r - 1.0 - _c) * 100.0
614:             if min_profit_threshold > _ceiling_pct:
615:                 return GridParams(..., reason="profit_floor_exceeds_spacing_cap(...)")
624:             return GridParams(..., reason=f"profit_per_grid_below_min({profit_per_grid_pct:.4f}%<{min_profit_threshold:.2f}%)")
```

Count derivation that determines the geometry being judged:

- `calculate_grid_spacing` (`:187-196`): `spacing = max(target_pct, min_for_profit)`, capped at `max_spacing_pct`, with `min_for_profit = k + maker_fee + (maker_fee+taker_fee)/2`.
- `calculate_num_grids` (`:239-242`): `n = floor(ln(upper/lower)/ln(1+spacing))`, then clamped to `[min_grids, max_grids]`.
- `generate_params` (`:547-557`): final spacing is re-derived from the bounds and the count.

The judged ppg therefore comes from the final re-derived geometry, not from the spacing chosen for the floor.

---

## 3. Canonical-winner basis

### 3.1 Exact inverse

```text
s_min(k) = (1 + k/100 + c)/(1 - c) - 1
ppg(s)   = (1 - c)(1 + s) - 1 - c
```

Verified for k ∈ {0.29, 0.459, 0.527, 0.607, 0.69, 1.0, 1.94}: `|ppg(s_min(k)) - k| < 1e-9`.
`s_min(0.527) = 0.567113423%`. Ceiling ppg at the spacing cap: `3.199352%`.

### 3.2 Winners admitted

Winners = 102 rows / 78 symbols.

| Statement | Result |
|---|---|
| Winner geometry satisfies 0.527% on its historical spacing | **96/102** |
| Winner band can host `n_min = 7` at 0.527% (exact band ≥ **4.037975673%**) | **98/102** |
| Winners admitted by the corrected arithmetic at the cohort floor | **98/102**; the four excluded winners are DOTUSDT (4.0077%), LTCUSDT (3.8475%), CRVUSDT (4.0362%), JTOUSDT (4.0037%) |

The 6 winners whose historical spacing is below 0.527% are not rejected for that reason: a band of at least 4.037975673% admits `n_min = 7` at or above 0.527%. Four winners are excluded by the 7-interval support floor (bands 3.8475–4.0362%) and are listed above; their historical ppg is 0.5007–0.5268%. Every admitted grid satisfies I1 (`ppg >= k_req`).

Retention of winners' historical ppg: 0.459% → 102/102; **0.527% → 96/102**; 0.607% → 91/102; 0.69% → 66/102.

### 3.3 Floor and normalization

- **0.527%**: the winners' p05 is 0.5272%, rounded to the decided parameter; it is not anchored on a single row (p00 = 0.459%, p10 = 0.607%).
- **n_min = 7**: the active meta-labeler's training support — the 2026-11-28 authoritative pools all have `num_grids >= 7`, and 6-grid candidates are outside the deployed model's input distribution. Historically one winner used 6 intervals (ONUSDT, band 25.58%, not a narrow-band case); seven intervals raise the exact band requirement to 4.037975673% and admit 98/102 winners, excluding the four narrow-band winners listed in §3.2.

The all-in microstructure floor is gross of fees, while ppg is net of `2c`. The exact conversion follows from the identity:

```text
P = (1-c)(1+S) - 1 - c        =>   S = (P + 2c)/(1-c)
require S >= M                =>   P >= M(1-c) - 2c
micro_net = max(0, M*(1-c) - 2c*100)      # M, micro_net in percent
```

Verified in the isolated proof: converting `micro_net` back to gross reproduces M exactly (error < 1e-9) for M ∈ {0.0878, 0.2955, 0.9215, 1.9424}. Micro floors are candidate-specific and absent from the workbook, so winner admission is stated at the cohort floor.

---

## 4. Defects fixed

| ID | Defect | Evidence |
|---|---|---|
| **D1** | Two fee bases for one invariant | Spacing uses `k + maker + (maker+taker)/2` = `k + 0.055%` (`:189-192`); ppg uses `c = 0.02%` (`:292-295`). At k=0.69 the spacing is 0.7450% instead of 0.730146%: **+0.0149 pp** |
| **D2** | Final geometry can fall below the requested floor | The count clamp re-derives spacing below the floor. Reproduced: band 3%, floor 0.69% → n clamped to 7, final spacing 0.424%, ppg **0.3831% < 0.69%** |
| **D3** | Cap check is nested inside the below-floor branch | A repair placed before `:600` would pre-empt the cap diagnosis. At band 25% and floor 3.5%, `s_min = 3.5407% > cap 3.24%`; repairing to n=6 yields spacing **3.7891% > cap**. The cap check must run first |
| **D4** | Cost floors and ppg use different bases | `micro_min_profit_required_pct` includes fees, spread and slippage (`microstructure:263-280`); ppg already nets `2c`. Direct comparison double-counts the fee. Converted exactly in §3.3 |

---

## 5. Target design

### 5.1 Invariants

- **I1** — Every `is_valid=True` grid satisfies `ppg(final_bounds, final_count) >= k_req - 1e-9`.
- **I2** — One fee basis: `c = (maker_fee + close_fee_rate)/2` in spacing and ppg.
- **I3** — The resolved floor `k_req` drives repair, validation, and the reason string.
- **I4** — A repaired grid satisfies `spacing <= max_spacing_pct` and `num_grids <= max_grids`.
- **I5** — Invalid inputs return an explicit rejection, never a valid grid and never an exception.

### 5.2 Floor resolution

```text
# calculator (generate_params), no cost context:
k_req = min_profit_pct                          if finite and > 0
      = grid.profit_grid_min_pct_cohort         elif finite and > 0
      = grid.profit_grid_min_pct_static_fallback otherwise

# enrichment (has microstructure costs), before the edge branches:
micro_net = max(0, M*(1-c) - 2c*100)            M = micro_min_profit_required_pct
k_req     = max(grid.profit_grid_min_pct_cohort, micro_net)   # passed explicitly
```

The dynamic floor is removed from admission; the cohort floor with the normalized all-in micro floor as a lower bound is the single gate floor. Callers without cost context (the API endpoint) resolve to the cohort floor, not the static fallback.

### 5.3 Parameters

| Parameter | Value |
|---|---|
| `k_cohort` | **0.527%** |
| `s_min(k_cohort)` | **0.567113423%** |
| `n_min` | **7** |
| band required at `n_min` | **4.037975673%** |
| active spacing target (`get_target_spacing_pct()`) | **0.7866798180%** |
| `max_grids` / `max_spacing_pct` | 175 / 0.0324 |
| ceiling ppg | 3.199352% |

### 5.4 Repair rule (only when final ppg < k_req)

```text
ratio    = upper/lower
s_min    = (1 + k_req/100 + c)/(1 - c) - 1
ceiling  = (1-c)(1+max_spacing_pct) - 1 - c          # checked first
n_target = floor(ln(ratio) / ln(1 + target) + eps)
n_max    = floor(ln(ratio) / ln(1 + s_min) + eps)
n_cap    = ceil (ln(ratio) / ln(1 + max_spacing_pct) - eps)
n_low    = max(n_min, n_cap, 2)
if n_low > max_grids or n_max < n_low: return band_too_narrow_for_floor(...)
n_repair = min(max(n_target, n_low), n_max, max_grids)
```

After repair, recompute every count-dependent value from `n_repair`:
`spacing = ratio^(1/n_repair)-1`, `ppg = calculate_profit_per_grid(...)`, and `expected_return = estimate_expected_return(n_repair, ppg)` (`expected_net_return_pct` follows). Verify `spacing <= max_spacing_pct` and `ppg >= k_req - 1e-9` before returning `is_valid=True`.

`eps = 1e-12` is required: at the exact boundary (4.037975673%) a naive `floor` returns 6 and rejects a feasible geometry; the proof reproduced this and passes with `eps`. Preferring `n_target` over `n_max` avoids shipping a grid denser than the empirical target when both satisfy the floor.

### 5.5 Reasons

- `profit_floor_exceeds_spacing_cap(floor=..., ceiling=..., @max_spacing=...)` — unchanged, checked before repair.
- `band_too_narrow_for_floor(band=..., n_min=..., band_required=..., k=...)` — the band cannot host `n_min` at `k_req`.
- `invalid_grid_bounds` — defensive only: the execution contract rejects invalid bounds before the gate, so the repair helper should never see `ratio <= 1` or non-finite values.

---

## 6. Implementation sequence

### S0 — Baseline
Record the commit and the workbook provenance in §1. Run the existing calculator and enrichment unit tests that cover this path:
`python -m pytest tests/unit/test_err091_floor_fixes.py tests/unit/test_decision_monitor.py tests/unit/test_execution_provenance.py tests/unit/test_arc01_geometry.py -q`.

### S1 — Exact helpers (`grid/formulas.py`)
Add `effective_fee_rate(maker, close)`, `required_spacing_for_profit(k_pct, c)`, `profit_pct_from_spacing(spacing, c)`, `net_floor_from_gross(micro_pct, c)`.
Verify identity for k ∈ {0.29, 0.459, 0.527, 0.607, 0.69, 1.0, 1.94}: error < 1e-9; and `net_floor_from_gross` round-trips to the gross floor (error < 1e-9).

### S2 — Spacing uses the inverse (`calculate_grid_spacing`, `:187-196`)
Replace `min_net + maker + avg_exit` with `required_spacing_for_profit(k, c)`; keep `max(target, required)` and the cap.
Verify `required_spacing_for_profit(0.527, c)` → 0.00567113423 and `(0.69, c)` → 0.00730146029. `calculate_grid_spacing` returns `max(target, required)`; with the active 0.7866798180% target, both currently resolve to 0.00786679818 and the floor binds only above that.

### S3 — ppg uses the same fee helper (`calculate_profit_per_grid`, `:292-295`)
Replace the inline `c` with `effective_fee_rate(...)`; do not change the formula. Golden case: 100→200, n=10 → ppg 7.135911%.

### S4 — Final-geometry gate (`generate_params`, `:592-628`)
1. Resolve `k_req` with the calculator precedence in §5.2 (explicit > cohort > static).
2. Check the cap first: if `k_req > ceiling` → `profit_floor_exceeds_spacing_cap`.
3. If final ppg `>= k_req - 1e-9`, continue unchanged.
4. Otherwise apply §5.4; recompute spacing, ppg, and expected return from the repaired count; re-check I1/I4.
5. If repair is impossible → `band_too_narrow_for_floor`.

### S5 — Configuration (`core/config.py`)
Set `GridConfig.min_grids = 7`; add `profit_grid_min_pct_cohort = 0.527` with `profit_grid_min_pct_cohort_source = "canonical_workbook_winners_+3pct_lt6h_p05"`. Keep `profit_grid_min_pct_static_fallback = 0.59` as the last resort. The calculator precedence is implemented in S4; the micro lower bound is applied in S6.

### S6 — Enrichment (`scanner/enrich_grid_params.py`)
1. In the block at `:1333-1339`, keep `micro_floor = md.ms_costs.min_profit_required_pct`, compute `c` from config, `micro_net = net_floor_from_gross(micro_floor, c)`, read `k_cohort` from config, and set `k_req = max(k_cohort, micro_net)`. Delete `base_floor`.
2. Replace all four target expressions with `k_req`: `dense_target` at `:1342`, `medium_target` at `:1359`, `big_target` at `:1422`, and `min_profit_pct=md.adaptive_value` at `:1533`.
3. Keep `micro_floor` for `is_viable` and the net-edge diagnostics; neither alters admission.
4. With one floor the three tier calls produce identical geometry, so admission is identical across tiers. The existing BIG upgrade condition (`:1476-1484`) can still label that same geometry BIG when net-edge clears 0.65 and EV comparison is unavailable (the fallback path sets `choose_big_by_ev = True`); the label is diagnostic and does not change admission.

---

## 7. Validation

| Check | Expected |
|---|---|
| `net_floor_from_gross` for M ∈ {0.0878, 0.2955, 0.9215, 1.9424} | gross equivalent equals M, error < 1e-9 |
| Floor precedence: None / NaN / 0 / explicit 0.9 | 0.527 / 0.527 / 0.527 / 0.9 |
| Inverse identity, 7 floor values | error < 1e-9 |
| Exact boundary 4.037975673% at k=0.527, n_min=7 | valid, n=7, ppg=0.527 |
| Just below 4.037975673% | `band_too_narrow_for_floor` |
| Band 1.74% / 3.00% at k=0.527 | `band_too_narrow_for_floor` |
| Band 6%, k=0.527 | n=7, spacing 0.8359%, ppg 0.7957%, expected return 1.7864% (recomputed) |
| Band 100%, k=0.527 | `grid_width_exceeds_policy` (geometric width 0.7071 > 0.70) |
| Floor 0.9%, band 6% | `band_too_narrow_for_floor(band_required=6.769883%)` |
| Floor 0.9%, band 3.85% | `band_too_narrow_for_floor(band_required=6.769883%)` |
| Floor 3.5% | `profit_floor_exceeds_spacing_cap` before repair |
| NaN / 0 / negative / None inputs | explicit rejection, no exception |
| 98 winners at k=0.527, n_min=7 | **98/102** admitted; four excluded (bands 3.8475–4.0362%); I1 guarantees ppg ≥ 0.527% |

The proof that produced these results ran in an isolated directory and was deleted after the run. The implementation must reproduce them as unit tests.

---

## 8. Acceptance criteria

1. No `is_valid=True` grid with `ppg < k_req - 1e-9`.
2. No `is_valid=True` grid with `spacing > max_spacing_pct` or `num_grids > max_grids`.
3. A geometry infeasible at `n_min` is reported as `band_too_narrow_for_floor`.
4. `profit_floor_exceeds_spacing_cap` is returned before any repair when `k_req > ceiling`.
5. `k_req` is resolved once with the §5.2 precedence and used by every caller.
6. After repair, `grid_spacing_pct`, `profit_per_grid_pct` and `expected_net_return_pct` are recomputed from the repaired count.
7. The four existing test files and Pyright pass.

---

## 9. Out of scope

- Band generation and widening.
- PnL, profitability, or future-candidate claims.
- Model artifacts.
- Any change to `max_grids`, `max_spacing_pct`, or the active spacing profile.

## 10. Reproduction appendix

- Winners: `General` rows with `pnl_pct >= 3` and `duration_hours < 6` → 102; `r = (price_range_high/price_range_low)^(1/grids_count)`; `ppg = (0.9998*r - 1 - 0.0002)*100`.
- Exact inverse: `s_min(k) = (1 + k/100 + 0.0002)/0.9998 - 1`.
- Net floor: `micro_net = max(0, M*(1-0.0002) - 0.04)`, with M in percent.
- Band requirement: `(1 + s_min(k))^n - 1`; n=7, k=0.527 → **4.037975673%**.
