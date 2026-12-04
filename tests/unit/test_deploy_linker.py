"""Tests for neutralgrid.live.candidate_deploy_linker — deploy-time linkage logging."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from neutralgrid.core.candidate_id import make_candidate_id
from neutralgrid.core.config import get_config
from neutralgrid.grid.execution_contract import (
    build_execution_provenance,
    resolve_geometric_execution_contract,
)
from neutralgrid.live.candidate_deploy_linker import (
    DeployLinker,
    _LEGACY_LINKAGE_COLUMNS,
)


def _provenance(lower: float, upper: float, leverage: int) -> dict:
    config = get_config()
    contract = resolve_geometric_execution_contract(
        lower,
        upper,
        leverage_min=config.grid.leverage_min,
        leverage_max=config.grid.leverage_max,
    )
    assert contract.is_valid and contract.leverage == leverage
    return build_execution_provenance(contract)


@pytest.fixture
def tmp_linkage_dir(tmp_path: Path) -> Path:
    """Provide a temporary directory for linkage files."""
    d = tmp_path / "linkage"
    d.mkdir()
    return d


class TestDeployLinker:
    """Tests for the DeployLinker class."""

    def _log_with_contract(self, linker: DeployLinker, *args, **kwargs):
        kwargs["execution_provenance"] = _provenance(
            float(kwargs["grid_lower"]),
            float(kwargs["grid_upper"]),
            int(kwargs["leverage"]),
        )
        return linker.log_deployment(*args, **kwargs)

    def test_log_creates_csv(self, tmp_linkage_dir: Path):
        """First log_deployment creates the CSV with headers."""
        linker = DeployLinker(linkage_dir=tmp_linkage_dir)
        candidate_id = self._candidate_id()
        self._log_with_contract(linker,
            candidate_id=candidate_id,
            strategy_id="ng_test_001",
            grid_lower=40000.0,
            grid_upper=40400.0,
            num_grids=30,
            leverage=10,
            deployment_ready=True,
        )
        assert linker.path.exists()

        # Verify CSV structure
        with open(linker.path, "r", newline="") as fh:
            reader = csv.DictReader(fh)
            rows = list(reader)
        assert len(rows) == 1
        assert rows[0]["candidate_id"] == candidate_id
        assert rows[0]["strategy_id"] == "ng_test_001"

    def test_legacy_header_is_readable_but_rejects_new_ready_rows(
        self, tmp_linkage_dir: Path
    ) -> None:
        """Old rows survive; new contract data is never dropped on append."""
        linker = DeployLinker(linkage_dir=tmp_linkage_dir)
        with open(linker.path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=_LEGACY_LINKAGE_COLUMNS)
            writer.writeheader()
            writer.writerow({
                "candidate_id": "legacy_candidate",
                "strategy_id": "ng_legacy_existing",
                "ev_24h": 3.5,
            })

        records = linker.load_all()
        assert records[0]["ev_horizon_pct"] == pytest.approx(3.5)

        with pytest.raises(ValueError, match="predates execution provenance"):
            self._log_valid(linker, strategy_id="ng_legacy_new")

        with open(linker.path, "r", newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            assert reader.fieldnames == _LEGACY_LINKAGE_COLUMNS
            assert len(list(reader)) == 1

    @staticmethod
    def _candidate_id(
        *,
        symbol: str = "BTCUSDT",
        scan_ts: str = "20260227_143000",
        grid_lower: float = 40000.0,
        grid_upper: float = 40400.0,
        num_grids: int = 30,
        leverage: int = 10,
    ) -> str:
        return make_candidate_id(
            symbol,
            scan_ts,
            grid_lower=grid_lower,
            grid_upper=grid_upper,
            num_grids=num_grids,
            leverage=leverage,
        )

    def _log_valid(
        self,
        linker: DeployLinker,
        *,
        strategy_id: str,
        scan_ts: str = "20260227_143000",
    ) -> dict:
        return self._log_with_contract(linker,
            self._candidate_id(scan_ts=scan_ts),
            strategy_id,
            deploy_time_utc="2026-02-27T15:00:00+00:00",
            grid_lower=40000.0,
            grid_upper=40400.0,
            num_grids=30,
            leverage=10,
            deployment_ready=True,
        )

    def test_append_only(self, tmp_linkage_dir: Path):
        """Multiple log_deployment calls append rows, not overwrite."""
        linker = DeployLinker(linkage_dir=tmp_linkage_dir)
        self._log_valid(linker, strategy_id="SID1", scan_ts="20260227_143000")
        self._log_valid(linker, strategy_id="SID2", scan_ts="20260227_143100")
        self._log_valid(linker, strategy_id="SID3", scan_ts="20260227_143200")

        with open(linker.path, "r", newline="") as fh:
            reader = csv.DictReader(fh)
            rows = list(reader)
        assert len(rows) == 3

    def test_deploy_time_utc_populated(self, tmp_linkage_dir: Path):
        """deploy_time_utc is auto-populated with current UTC time."""
        linker = DeployLinker(linkage_dir=tmp_linkage_dir)
        row = self._log_valid(linker, strategy_id="SID")
        assert row["deploy_time_utc"]
        assert "T" in row["deploy_time_utc"]  # ISO format

    def test_symbol_extracted_from_candidate_id(self, tmp_linkage_dir: Path):
        """Symbol is extracted from the candidate_id."""
        linker = DeployLinker(linkage_dir=tmp_linkage_dir)
        candidate_id = self._candidate_id(
            symbol="ETHUSDT",
            scan_ts="20260227_120000",
            grid_lower=2000.0,
            grid_upper=2020.0,
            num_grids=20,
            leverage=10,
        )
        row = self._log_with_contract(linker,
            candidate_id,
            "SID",
            grid_lower=2000.0,
            grid_upper=2020.0,
            num_grids=20,
            leverage=10,
            deployment_ready=True,
        )
        assert row["symbol"] == "ETHUSDT"
        assert row["scan_ts"] == "20260227_120000"
        assert row["config_hash"] == candidate_id.rsplit("_", 1)[-1]

    def test_unicode_symbol_generated_by_candidate_id_contract_is_accepted(
        self, tmp_linkage_dir: Path
    ) -> None:
        linker = DeployLinker(linkage_dir=tmp_linkage_dir)
        candidate_id = self._candidate_id(
            symbol="币安人生USDT",
            scan_ts="20260626_140532",
            grid_lower=0.1,
            grid_upper=0.101,
            num_grids=20,
            leverage=10,
        )

        row = self._log_with_contract(linker,
            candidate_id,
            "SID_UNICODE",
            deploy_time_utc="2026-06-26T15:00:00+00:00",
            grid_lower=0.1,
            grid_upper=0.101,
            num_grids=20,
            leverage=10,
            deployment_ready=True,
        )

        assert row["symbol"] == "币安人生USDT"
        assert row["candidate_id"] == candidate_id

    def test_load_all_returns_records(self, tmp_linkage_dir: Path):
        """load_all returns list of all logged records."""
        linker = DeployLinker(linkage_dir=tmp_linkage_dir)
        self._log_valid(linker, strategy_id="SID1", scan_ts="20260227_143000")
        self._log_valid(linker, strategy_id="SID2", scan_ts="20260227_143100")

        records = linker.load_all()
        assert len(records) == 2

    def test_load_all_empty_when_no_file(self, tmp_linkage_dir: Path):
        """load_all returns empty list when no CSV exists."""
        linker = DeployLinker(linkage_dir=tmp_linkage_dir)
        assert linker.load_all() == []

    def test_get_strategy_ids_for_candidate(self, tmp_linkage_dir: Path):
        """get_strategy_ids_for_candidate returns correct strategy_ids."""
        linker = DeployLinker(linkage_dir=tmp_linkage_dir)
        cid_a = self._candidate_id(scan_ts="20260227_143000")
        self._log_valid(linker, strategy_id="SID_1", scan_ts="20260227_143000")
        self._log_valid(linker, strategy_id="SID_2", scan_ts="20260227_143000")
        self._log_valid(linker, strategy_id="SID_3", scan_ts="20260227_143100")

        sids = linker.get_strategy_ids_for_candidate(cid_a)
        assert "SID_1" in sids
        assert "SID_2" in sids
        assert "SID_3" not in sids

    def test_get_candidate_id_for_strategy(self, tmp_linkage_dir: Path):
        """get_candidate_id_for_strategy returns correct candidate_id."""
        linker = DeployLinker(linkage_dir=tmp_linkage_dir)
        cid = self._candidate_id()
        self._log_valid(linker, strategy_id="SID_Y")

        assert linker.get_candidate_id_for_strategy("SID_Y") == cid
        assert linker.get_candidate_id_for_strategy("NONEXISTENT") is None

    def test_log_deployment_from_row(self, tmp_linkage_dir: Path):
        """log_deployment_from_row extracts fields from a dict-like row."""
        linker = DeployLinker(linkage_dir=tmp_linkage_dir)
        candidate_id = self._candidate_id(
            symbol="SOLUSDT",
            scan_ts="20260227_100000",
            grid_lower=80.0,
            grid_upper=81.0,
            num_grids=25,
            leverage=10,
        )
        candidate_row = {
            "candidate_id": candidate_id,
            "grid_lower": 80.0,
            "grid_upper": 81.0,
            "num_grids": 25,
            "leverage": 10,
            "capital_fraction": 0.5,
            "grid_spacing_pct": 1.6,
            "profit_per_grid_pct": 0.45,
            "score": 85.0,
            "ev_score": 2.5,
            "ev_horizon_pct": 3.4,
            "meta_prob": 0.72,
            "meta_prob_source": "enrich",
            "deployment_score": 97.0,
            "deployment_ready": True,
            **_provenance(80.0, 81.0, 10),
        }
        row = linker.log_deployment_from_row(candidate_row, "ng_sol_001", pipeline_version="6.5.6")
        assert row["candidate_id"] == candidate_id
        assert row["pipeline_version"] == "6.5.6"
        assert row["scan_score"] == pytest.approx(85.0)
        assert row["ev_horizon_pct"] == pytest.approx(3.4)
        assert row["meta_prob_source"] == "enrich"
        assert row["deployment_score"] == pytest.approx(97.0)
        assert row["execution_contract_valid"] is True

    def test_config_fields_preserved(self, tmp_linkage_dir: Path):
        """Grid config fields are stored in the CSV."""
        linker = DeployLinker(linkage_dir=tmp_linkage_dir)
        candidate_id = self._candidate_id(
            grid_lower=1000.0,
            grid_upper=1010.0,
            num_grids=50,
            leverage=10,
        )
        self._log_with_contract(linker,
            candidate_id,
            "SID",
            grid_lower=1000.0,
            grid_upper=1010.0,
            num_grids=50,
            leverage=10,
            deployment_ready=True,
        )
        records = linker.load_all()
        assert float(records[0]["grid_lower"]) == 1000.0
        assert int(float(records[0]["num_grids"])) == 50

    @pytest.mark.parametrize(
        ("candidate_id", "strategy_id", "message"),
        [
            ("", "SID", "candidate_id"),
            ("not-a-candidate", "SID", "candidate_id"),
            ("BTCUSDT_20260227_143000_a1b2c3d4", "", "strategy_id"),
            ("BTCUSDT_20260227_143000_a1b2c3d4", "nan", "strategy_id"),
        ],
    )
    def test_rejects_missing_or_malformed_identity(
        self,
        tmp_linkage_dir: Path,
        candidate_id: str,
        strategy_id: str,
        message: str,
    ) -> None:
        linker = DeployLinker(linkage_dir=tmp_linkage_dir)
        with pytest.raises(ValueError, match=message):
            self._log_with_contract(linker,
                candidate_id,
                strategy_id,
                grid_lower=40000.0,
                grid_upper=40400.0,
                num_grids=30,
                leverage=10,
            )

    def test_rejects_candidate_config_hash_mismatch(self, tmp_linkage_dir: Path) -> None:
        linker = DeployLinker(linkage_dir=tmp_linkage_dir)
        candidate_id = self._candidate_id()

        with pytest.raises(ValueError, match="config hash"):
            self._log_with_contract(linker,
                candidate_id,
                "SID",
                grid_lower=39000.0,
                grid_upper=40400.0,
                num_grids=30,
                leverage=10,
                deployment_ready=True,
            )

    def test_rejects_deployment_before_candidate_scan(self, tmp_linkage_dir: Path) -> None:
        linker = DeployLinker(linkage_dir=tmp_linkage_dir)
        with pytest.raises(ValueError, match="precedes candidate scan"):
            self._log_with_contract(linker,
                self._candidate_id(),
                "SID",
                deploy_time_utc="2026-02-27T14:00:00+00:00",
                grid_lower=40000.0,
                grid_upper=40400.0,
                num_grids=30,
                leverage=10,
                deployment_ready=True,
            )

    def test_same_strategy_candidate_pair_is_idempotent(self, tmp_linkage_dir: Path) -> None:
        linker = DeployLinker(linkage_dir=tmp_linkage_dir)
        self._log_valid(linker, strategy_id="SID")
        self._log_valid(linker, strategy_id="SID")

        assert len(linker.load_all()) == 1

    def test_strategy_cannot_link_to_different_candidates(self, tmp_linkage_dir: Path) -> None:
        linker = DeployLinker(linkage_dir=tmp_linkage_dir)
        self._log_valid(linker, strategy_id="SID", scan_ts="20260227_143000")

        with pytest.raises(ValueError, match="already linked"):
            self._log_valid(linker, strategy_id="SID", scan_ts="20260227_143100")

    def test_rejects_non_ready_deployment(self, tmp_linkage_dir: Path) -> None:
        linker = DeployLinker(linkage_dir=tmp_linkage_dir)
        with pytest.raises(ValueError, match="deployment_ready"):
            self._log_with_contract(linker,
                self._candidate_id(),
                "SID",
                grid_lower=40000.0,
                grid_upper=40400.0,
                num_grids=30,
                leverage=10,
                deployment_ready=False,
            )


    def test_ready_row_without_execution_contract_is_rejected(
        self, tmp_linkage_dir: Path
    ) -> None:
        linker = DeployLinker(linkage_dir=tmp_linkage_dir)
        with pytest.raises(ValueError, match="execution provenance is required"):
            linker.log_deployment(
                self._candidate_id(),
                "SID_MISSING_CONTRACT",
                grid_lower=40000.0,
                grid_upper=40400.0,
                num_grids=30,
                leverage=10,
                deployment_ready=True,
            )

    def test_execution_contract_is_persisted(self, tmp_linkage_dir: Path) -> None:
        linker = DeployLinker(linkage_dir=tmp_linkage_dir)
        self._log_valid(linker, strategy_id="SID_CONTRACT")

        record = linker.load_all()[0]
        assert record["execution_contract_valid"] is True
        assert record["execution_leverage_policy_enforced"] is True
        assert float(record["execution_grid_lower"]) == pytest.approx(40000.0)
        assert float(record["execution_grid_upper"]) == pytest.approx(40400.0)
