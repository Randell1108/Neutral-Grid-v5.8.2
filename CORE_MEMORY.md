# Core project memory

## FASTWIN observation window and inventory holding age - operator instruction, 2026-11-05

User statement, preserved verbatim:

> Preserve current authority: 360-minute holding limit; regenerate outcomes with the seven-hour target

For the resumed November 5 retraining, retain the active target of first reaching net +3% within seven hours and 420 complete one-minute observations. Use the canonical 360-minute maximum inventory holding age for both forecasting and canonical-configuration simulations. These are separate parameters. Regenerate outcomes; do not restamp the old 420-minute-holding results as authoritative. Canonical simulations remain explicitly simulated outcomes, with the authorized source weight 1.0; forecasting rows retain weight 0.5.

The full-pool CLI now obtains its holding age from TRAINING_ENGINE_DEFAULTS; unrelated ad-hoc commands retain their previous behavior. The engine authority guard, target, model features, estimator, calibration selection and promotion gates are unchanged. Isolated baseline/corrected tests, an actual preserved market-window check and installed verification are recorded under data/retrain_all_20261105/holding_limit_test and holding_limit_installed_tests.log. Those checks establish producer correctness, not model accuracy or promotion.

## HMM promotion restoration - operator instruction, 2026-11-05

User statement, preserved verbatim:

> Remove the unconditional HMM promotion block and restore the previous promotion gates while keeping the validated data and integrity safeguards. Test in isolation before implementation, then resume retraining. Review, validate and report.

The October 28 unconditional `predictive_quality_policy_not_approved` rejection has been removed from canonical promotion. Retain the 180-day declared window, at least 162 observed days, exactly 50 canonical accepted and trained symbols, finite walk-forward admission rate at least 0.50, chronological evaluation evidence, convergence evidence, and strict modern bundle validation. Promotion uses the existing atomic manifest writer. The admission rate is not predictive accuracy; predictive quality remains unestablished by that statistic alone. Future canonical retraining does not require a new approval merely because no independent predictive-quality protocol exists.

Do not discard source receipts or fabricate missing candles to satisfy coverage. The November 5 recovery uses separately receipted Binance futures REST observations for the missing October 28 archive date and preserves that mixed-source provenance. That specific recovery is not an automatic future-data-repair policy. Direct noncanonical promotion requires recorded requested-symbol evidence; absence remains a conditional rejection.

Implementation evidence: `data/retrain_all_20261105/promotion_restore/validation_receipt.json`, `gate_installation.json`, `gate_installed_tests.log`, and `gate_installed_pyright.log`. Before implementation, the valid-bundle regression reproduced the unconditional rejection; isolated tests then passed. Installed verification passed 179 tests and zero Pyright errors/warnings. Retraining outcomes are recorded separately; these checks alone do not establish model performance.

## FASTWIN terminal evidence — operator instruction, 2026-11-03

User statement, preserved verbatim:

> For the active FASTWIN training target contract, the active target asks whether net PnL first reached **+3% within seven hours**. Final profit and total duration can and do establish that

Operational meaning: a verified terminal net PnL of at least +3%, with a recorded positive lifetime no greater than seven hours, establishes a **positive binary FASTWIN label**. Apply this rule across the canonical workbook, not just the October 2026 scoped cohort. Determine elapsed time from recorded UTC start/end timestamps, retain the outcome's existing net-PnL basis, and preserve all identity, feature, HMM-lineage and leakage gates.

The exact first-crossing time remains unknown: do not write bot duration into `time_to_target_hours`. Store the terminal elapsed time separately as an upper bound. A terminal loss, final PnL below +3%, or an end later than seven hours does not establish a negative FASTWIN label; earlier attainment remains possible. Unresolved or contradictory live evidence stays excluded rather than becoming an invented negative.

For the explicit active FASTWIN hybrid route, retain every evidence-admitted canonical execution after identity/feature validation. Apply the per-symbol cap to the simulated population separately. Unknown live outcomes must not displace valid backtest events before exclusion. No request to fit or replace a model is implied by this admission rule.

Implementation and verification: `src/neutralgrid/training/fastwin_labels.py`, `retrain_meta_labeler.py`, `src/neutralgrid/training/unified_training_builder.py`, and `reports/fastwin_terminal_admission_20261103/REPORT.md`.

## Blocker review workflow — operator instruction, 2026-11-04

When a task reaches a blocking situation, challenge the finding instead of treating the first diagnosis as final. The operator requests independent agent swarms to review the evidence, rebut proposed explanations and identify solutions compatible with the code architecture. Search the web when external facts or current documentation are necessary; prefer authoritative primary sources and distinguish those facts from local evidence.

Compare the independent findings, resolve disagreements with reproducible checks, and present a solution or a clearly differentiated list of proposals to the user for possible application. Test viable proposals in isolated environments before recommending their application, and delete task-owned temporary files after testing. A successful synthetic test proves only the behavior it exercises; it does not prove missing historical facts or make invented data authoritative. Explicitly identify proposals that cannot yet be validated and the evidence they require.

Preserve existing model, data-integrity, leakage and provenance requirements unless a separately authorized change is reviewed and verified. Do not silently apply a proposed workaround merely because the original task is blocked. Existing explicit user authorization for a concrete action remains sufficient; this workflow does not require repeated permission requests for already authorized work.

## Factual reporting and operational acceptance — operator instruction, 2026-11-05

User statement, preserved verbatim:

> Save it in your memory, you can't deliver a statement to the user that hasn't been factual proven to be correct. Review, validate and report.

Every factual completion, repair, readiness, performance or recovery claim must be supported by inspected evidence for the exact claimed scope and environment. State observations, inference, proposals and unknowns separately. Test counts, mocked integration tests, type checks, filesystem probes and CLI help/status success do not establish that authenticated Brave capture, current source validation and scanner verdict delivery work together in the installed runtime.

For a live scanner, report component validation separately from operational acceptance. Do not call the complete workflow working, repaired, ready or verified end-to-end until one authorized fresh full-roster cycle has actually completed through the current browser runtime, exact native-ID capture, required source/L2 validation, single ingestion/evaluation, original archive, independent evidence checks and report delivery. Preserve all existing guards. A blocked live attempt means operational acceptance is not established, even when isolated tests pass. Historical success does not prove current access or durable stability. Performance targets remain unproven until measured under the declared live conditions.

Correct overbroad claims explicitly and retain the original evidence rather than rewriting historical receipts. The November 5 browser-runtime repair passed isolated tests and actual filesystem probes, but its live attempt was denied at the Binance origin-access gate before capture. No current verdict was produced. The earlier documented capture-only fallback still invoked Python for check-capture and was not a complete solution to a runtime unable to launch Python; the later external-authorization mode addressed this in code/tests, with live end-to-end acceptance still unproven. See outputs/audits/live_verdict_claim_review_20261105/REPORT.md.

## Mathematical evidence cohorts - operator instruction, 2026-11-05

User statement, preserved verbatim:

> use mathematical cohort instead of ambiguous verbatim for calculations

Apply explicit, reproducible numerical predicates to classify evidence. For execution reconciliation, let F be the sum of exact bot/order-owned deduplicated fill quantities, E the native final executed quantity, and O the ordered quantity, preserving original units and source precision. The verified full-execution cohort requires F = E = O > 0; partial execution requires 0 < F = E < O; zero execution requires F = E = 0 < O. Missing operands remain unresolved and contradictory operands are conflicts. State the equations, source records, result and remaining prerequisites instead of substituting descriptive labels for calculation.

Ordered quantity may supply execution quantity when their equality is verified. It is not a universal identity: the preserved native FORMUSDT order 1760764359 records 156 executed versus 486.7 ordered, with Canceled final status, and the owned CSV fills sum to 156. Keep this actual partial execution in calculations using its executed quantity; do not discard it or replace it with the larger ordered quantity. Verification is recorded in reports/terminal_training_recovery_20261105/browser_form_review.json. This distinction preserves the user's existing instructions against fabricated values and weakened training gates.

Execution-quantity equality alone does not establish a FASTWIN outcome. Target admission still requires verified identity, causal predictor evidence and a mathematically sufficient outcome proof. A sampled maximum, final loss or missing crossing time must not be converted into an invented negative label.


## Agent improvement mandate - operator instruction, 2026-11-19

User statement, preserved verbatim:

> As an agent you have to improve code technics, not just replace back old code. Create proven new improvements to architecture. Mathematical and structural cohort as imperative, that is your priority

Operational meaning: reverting to a previously deployed revision is not an acceptable answer to a regression. The agent must produce proven architectural or methodological improvements, validated against measured evidence, rather than restoring prior code. Mathematical and structural cohort definitions (explicit numerical predicates, deduplication and classification discipline, reproducible cohorts) are mandatory and take priority over convenience edits. Any proposed change must be shown to work by measurement and must not weaken an existing safety or promotion gate.

## User instructions - operator instruction, 2026-11-20

User statement, preserved verbatim:

> Do not add unnecessary tests, filters, scans, audits and any other type of commands that are not related to the task at hand. Any new bug, error or issue that appears and it is not directly linked to this request and does not help finish current task needs to be absolutely ignored, do disregard them. Create or follow best practices to isolate and resolve it without introducing new issues. Print the config actually used, print the input's provenance (path, mtime, row count, label rate) before quoting any metric, and read the gate predicate in code before naming it as a cause. Prevent unexpected runtime crashes by writing resilient code that anticipates and handles failures gracefully for your final proven report of fixes. Use strategic error prevention to avoid writing them in the first place. Use best practices in healthy training as deduplication and classification. Any suggested modification does not need to create a new problem. Delete all temp files after testing is over. Do not hallucinate and do not make assumptions. Do not modify any line of code unless specifically instructed by the user. Review, validate and report.

These commands are collectively called **User instructions**.
