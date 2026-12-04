from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import AsyncMock, patch

import numpy as np
import pandas as pd

from scripts.backfill_training_features import TrainingDataBackfiller


def test_recomputed_invalid_fit_cannot_preserve_old_finite_values(tmp_path):
    source = tmp_path / "input.xlsx"
    target = tmp_path / "output.xlsx"
    pd.DataFrame([{
        "strategy_id": "123", "symbol": "TESTUSDT",
        "start_time_utc": "2026-01-01T00:00:00", "survival_prob": 1.0,
        "ou_halflife": 12.0, "ev_score": 5.0, "ev_contract_fingerprint": "old",
    }]).to_excel(source, index=False)
    backfiller = TrainingDataBackfiller()
    invalidated = ("survival_prob", "ou_halflife", "ev_score", "ev_contract_fingerprint")
    values: dict[str, Any] = {name: np.nan for name in invalidated}
    values["_invalidated_stochastic_fields"] = invalidated
    with patch.object(backfiller, "init_client", AsyncMock()), \
         patch.object(backfiller, "close_client", AsyncMock()), \
         patch.object(backfiller, "backfill_single_bot", AsyncMock(return_value=values)):
        asyncio.run(backfiller.backfill_all(str(source), str(target)))
    output = pd.read_excel(target)
    assert output.loc[0, list(invalidated)].isna().all()
    assert "_invalidated_stochastic_fields" not in output
    assert pd.read_excel(source).loc[0, "survival_prob"] == 1.0
