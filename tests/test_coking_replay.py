"""Regression tests for coking-gated persistence, rollback split/whole parity,
healthy-bed quorum adjudication receipts, HTTP replay-group submission, and the
full-load time/memory budget taken from the pre-change status quo.
"""

from __future__ import annotations

import contextlib
import io
import json
import unittest
from decimal import Decimal

from coaltar_hydro_denitro.cli import main as cli_main
from coaltar_hydro_denitro.coking_drift_gate import (
    CokingDriftConfig,
    CokingDriftGate,
    DECISION_QUORUM_HOLD,
    DECISION_RELEASED,
    CODE_NO_HEALTHY_BEDS,
    CODE_OPERATOR_OVERRIDE,
    CODE_QUORUM_INSUFFICIENT,
    CODE_QUORUM_MET,
)
from coaltar_hydro_denitro.hydro_replay_bench.service import (
    FULL_LOAD_ELAPSED_BUDGET_MS,
    FULL_LOAD_PEAK_MEMORY_BUDGET_KIB,
    HydroReplayBenchmarker,
)
from coaltar_hydro_denitro.http_api import HydroApiDispatcher
from coaltar_hydro_denitro.pipeline import HydroDenitroPipeline, PipelineConfig
from coaltar_hydro_denitro.catalyst_bed_slice import BedTelemetrySample


def _row(train: str, tier: int, seq: int, temp: float, h2: float, rate: float,
         lhsv: float = 0.6, nitrogen: float = 4300.0, hour: float | None = None) -> BedTelemetrySample:
    return BedTelemetrySample(
        reactor_train=train,
        bed_tier=tier,
        sample_seq=seq,
        run_cycle_hour=float(10.0 + seq * 3.0) if hour is None else hour,
        bed_temp_c=temp,
        h2_partial_mpa=h2,
        lhsv_per_hr=lhsv,
        feed_nitrogen_ppm=nitrogen,
        observed_denitro_rate=rate,
    )


def _healthy_beds(train: str, tiers: tuple[int, ...], seq_offset: int = 0) -> list[BedTelemetrySample]:
    rows: list[BedTelemetrySample] = []
    for tier in tiers:
        for seq in (1, 2):
            rows.append(_row(train, tier, seq_offset + seq, 394.0 + tier * 0.5, 15.0, 0.94))
    return rows


def _coked_beds(train: str, tiers: tuple[int, ...]) -> list[BedTelemetrySample]:
    rows: list[BedTelemetrySample] = []
    for tier in tiers:
        for seq in (1, 2):
            rows.append(_row(train, tier, seq, 458.0 + tier, 9.2, 0.27, nitrogen=5200.0))
    return rows


class TestCokingGatedPersistence(unittest.TestCase):
    """A quarantined coked bed must never influence the persisted model."""

    def setUp(self) -> None:
        self.bench = HydroReplayBenchmarker()
        self.corpus = self.bench.generate_coking_replay_samples(seed=2611)
        self.coked_key = "TRAIN-A:B4"
        self.healthy = tuple(row for row in self.corpus if row.bed_key != self.coked_key)

    def test_whole_commit_gates_coked_bed_before_step_and_matches_healthy_only(self) -> None:
        with HydroDenitroPipeline(PipelineConfig(db_path=":memory:")) as p_all, \
                HydroDenitroPipeline(PipelineConfig(db_path=":memory:")) as p_good:
            r_all = p_all.commit_batch("gate-all", list(self.corpus))
            r_good = p_good.commit_batch("gate-good", list(self.healthy))

            self.assertIn(self.coked_key, r_all["quarantined_beds"])
            self.assertEqual(r_all["decision"], DECISION_RELEASED)
            self.assertEqual(r_all["decision_code"], CODE_QUORUM_MET)
            self.assertIn("TRAIN-A:B4:1", r_all["excluded_sample_ids"])
            self.assertEqual(r_all["model_samples_used"], len(self.healthy))
            self.assertEqual(r_all["weights"], r_good["weights"])
            self.assertEqual(r_all["bias"], r_good["bias"])
            self.assertEqual(r_all["readout_digest"], r_good["readout_digest"])

            # The exact rational fold must not even contain the coked sample ids.
            committed_ids = p_all._folder.state.committed_sample_ids
            self.assertNotIn("TRAIN-A:B4:1", committed_ids)
            self.assertNotIn("TRAIN-A:B4:2", committed_ids)
            self.assertNotIn("TRAIN-A:B4:3", committed_ids)

            # The weights stored in the SQLite checkpoint are the gated weights.
            persisted = p_all.ledger.get_active_generation().optimizer_snapshot
            self.assertEqual(persisted["weights"], r_good["weights"])
            self.assertEqual(persisted["bias"], r_good["bias"])

    def test_predictions_are_identical_to_healthy_only_model(self) -> None:
        with HydroDenitroPipeline(PipelineConfig(db_path=":memory:")) as p_all, \
                HydroDenitroPipeline(PipelineConfig(db_path=":memory:")) as p_good:
            p_all.commit_batch("pred-all", list(self.corpus))
            p_good.commit_batch("pred-good", list(self.healthy))
            self.assertEqual(p_all.predict_samples(self.healthy), p_good.predict_samples(self.healthy))


class TestRollbackSplitReplayParity(unittest.TestCase):
    """After rollback, partitioned replay through the commit interface equals one whole commit."""

    def setUp(self) -> None:
        self.bench = HydroReplayBenchmarker()
        self.corpus = self.bench.generate_coking_replay_samples(seed=2611)

    def test_grouped_split_replay_after_rollback_matches_whole_exactly(self) -> None:
        with HydroDenitroPipeline(PipelineConfig(db_path=":memory:")) as p_whole, \
                HydroDenitroPipeline(PipelineConfig(db_path=":memory:")) as p_split:
            whole = p_whole.commit_batch("parity-whole", list(self.corpus))

            contaminated = p_split.commit_batch("parity-fault-ingest", list(self.corpus))
            self.assertEqual(contaminated["decision"], DECISION_RELEASED)
            rollback = p_split.rollback_to_generation(
                target_generation=0, expected_generation=contaminated["generation_id"]
            )
            self.assertEqual(rollback["quarantined_beds"], [])
            self.assertEqual(rollback["bias"], "0.85000000000")

            replay = p_split.replay_corpus(
                self.corpus, chunk_size=4, group_key="parity-group",
                batch_key_prefix="parity-chunk",
            )
            final = replay["final_receipt"]
            self.assertEqual(replay["chunk_count"], 5)
            self.assertTrue(final["replay_group_parity"])
            self.assertEqual(final["weights"], whole["weights"])
            self.assertEqual(final["bias"], whole["bias"])
            self.assertEqual(final["readout_digest"], whole["readout_digest"])

            healthy = tuple(row for row in self.corpus if row.bed_key != "TRAIN-A:B4")
            self.assertEqual(p_split.predict_samples(healthy), p_whole.predict_samples(healthy))

            # Intermediate staging chunks never advanced the ledger generation.
            for staged in replay["chunk_receipts"]:
                self.assertFalse(staged["committed"])
                self.assertEqual(staged["decision"], "replay_group_staging")

    def test_plain_incremental_commits_keep_step_semantics(self) -> None:
        # The default commit path remains a per-batch gradient step trajectory;
        # parity across partitions is provided by the explicit replay group.
        rows = self.bench.generate_synthetic_bed_samples(count=12, seed=21)
        with HydroDenitroPipeline(PipelineConfig(db_path=":memory:")) as p:
            r1 = p.commit_batch("step-1", list(rows[:6]), expected_generation=0)
            r2 = p.commit_batch("step-2", list(rows[6:]), expected_generation=r1["generation_id"])
            self.assertEqual(r1["step_index"], 1)
            self.assertEqual(r2["step_index"], 2)
            self.assertEqual(r2["generation_id"], r1["generation_id"] + 1)


class TestQuorumAdjudication(unittest.TestCase):
    """Too few healthy beds -> quorum hold with an explanatory receipt; override/recovery work."""

    def test_sub_quorum_hold_freezes_last_certified_model_and_reason(self) -> None:
        cfg = PipelineConfig(db_path=":memory:", min_healthy_beds=3)
        with HydroDenitroPipeline(cfg) as p:
            base_rows = _healthy_beds("TRAIN-Q", (1, 2, 3))
            base = p.commit_batch("quorum-base", base_rows)
            base_state = p.get_state()
            self.assertEqual(base["decision"], DECISION_RELEASED)

            deficient = _healthy_beds("TRAIN-Q", (1, 2)) + _coked_beds("TRAIN-X", (5, 6, 7, 8))
            hold = p.commit_batch("quorum-hold", deficient)
            state_after = p.get_state()

            self.assertEqual(hold["decision"], DECISION_QUORUM_HOLD)
            self.assertEqual(hold["decision_code"], CODE_QUORUM_INSUFFICIENT)
            self.assertFalse(hold["model_updated"])
            self.assertIn("2 healthy bed(s) < required 3", hold["decision_reason"])
            self.assertEqual(hold["adjudication"]["healthy_bed_count"], 2)
            self.assertEqual(hold["adjudication"]["excluded_sample_count"], 8)
            # Model weights/bias stay exactly at the last quorum-certified checkpoint.
            self.assertEqual(state_after["weights"], base_state["weights"])
            self.assertEqual(state_after["bias"], base_state["bias"])
            # The quarantine registry and audit generation are still persisted.
            self.assertIn("TRAIN-X:B5", state_after["quarantined_beds"])
            self.assertGreater(state_after["generation_id"], base["generation_id"])

            # Recovery with enough healthy beds releases and steps again.
            recovered = _healthy_beds("TRAIN-Q", (1, 2, 3, 4), seq_offset=100)
            rrec = p.commit_batch("quorum-recover", recovered)
            self.assertEqual(rrec["decision"], DECISION_RELEASED)
            self.assertEqual(rrec["decision_code"], CODE_QUORUM_MET)
            self.assertEqual(rrec["step_index"], 2)

    def test_all_beds_coked_uses_no_healthy_code(self) -> None:
        from coaltar_hydro_denitro.reactor_shard_fold import FoldQuantizedReadout

        gate = CokingDriftGate(CokingDriftConfig(min_healthy_beds=3))
        rows = _coked_beds("TRAIN-X", (1, 2, 3))
        zero = Decimal("0.00000000000")
        readout = FoldQuantizedReadout(
            generation=0, active_count=6, total_weight=Decimal("6.00000000000"),
            mean_features=(zero, zero, zero, zero), mean_target=zero,
            mean_cross=(zero, zero, zero, zero), readout_digest="0" * 64,
        )
        report = gate.evaluate_batch(rows, readout, expected_generation=0, next_generation=1)
        ruling = gate.adjudicate(report, healthy_sample_count=0, excluded_sample_count=6)
        self.assertEqual(ruling.decision, DECISION_QUORUM_HOLD)
        self.assertEqual(ruling.decision_code, CODE_NO_HEALTHY_BEDS)
        self.assertFalse(ruling.model_updated)

    def test_force_release_records_operator_override(self) -> None:
        with HydroDenitroPipeline(PipelineConfig(db_path=":memory:", min_healthy_beds=3)) as p:
            deficient = _healthy_beds("TRAIN-Q", (1, 2)) + _coked_beds("TRAIN-X", (5, 6))
            receipt = p.commit_batch("quorum-override", deficient, force_release=True)
            self.assertEqual(receipt["decision"], DECISION_RELEASED)
            self.assertEqual(receipt["decision_code"], CODE_OPERATOR_OVERRIDE)
            self.assertTrue(receipt["adjudication"]["operator_override"])
            self.assertTrue(receipt["model_updated"])

    def test_per_commit_threshold_override(self) -> None:
        with HydroDenitroPipeline(PipelineConfig(db_path=":memory:", min_healthy_beds=3)) as p:
            two_good = _healthy_beds("TRAIN-Q", (1, 2))
            receipt = p.commit_batch("threshold-override", two_good, min_healthy_beds=2)
            self.assertEqual(receipt["decision"], DECISION_RELEASED)
            self.assertEqual(receipt["adjudication"]["required_healthy_beds"], 2)


class TestHttpCokingReplayAndQuorum(unittest.TestCase):
    """The existing bed commit HTTP contract carries group replay and rulings."""

    def setUp(self) -> None:
        self.bench = HydroReplayBenchmarker()
        self.pipeline = HydroDenitroPipeline(PipelineConfig(db_path=":memory:"))
        self.dispatcher = HydroApiDispatcher(pipeline=self.pipeline, benchmarker=self.bench)

    def tearDown(self) -> None:
        self.pipeline.close()

    def test_http_group_replay_matches_http_whole_commit(self) -> None:
        records = [r.to_dict() for r in self.bench.generate_coking_replay_samples(seed=2611)]

        # Whole-batch reference lives on its own clean pipeline.
        whole_pipeline = HydroDenitroPipeline(PipelineConfig(db_path=":memory:"))
        whole_dispatcher = HydroApiDispatcher(pipeline=whole_pipeline, benchmarker=self.bench)
        try:
            status_w, whole = whole_dispatcher.dispatch(
                "POST", "/api/v1/beds/commit",
                json.dumps({"batch_key": "http-whole", "records": records}).encode(),
            )
            self.assertEqual(status_w, 200)
        finally:
            whole_pipeline.close()

        # Split topology on the shared dispatcher: contaminated ingest, rollback,
        # then grouped replay through the same commit endpoint.
        status_b, bad = self.dispatcher.dispatch(
            "POST", "/api/v1/beds/commit",
            json.dumps({"batch_key": "http-fault", "records": records}).encode(),
        )
        self.assertEqual(status_b, 200)
        status_rb, rb = self.dispatcher.dispatch(
            "POST", "/api/v1/beds/rollback",
            json.dumps({"target_generation": 0, "expected_generation": bad["generation_id"]}).encode(),
        )
        self.assertEqual(status_rb, 200)

        chunks = [records[i:i + 4] for i in range(0, len(records), 4)]
        final = None
        for index, chunk in enumerate(chunks):
            body = {
                "batch_key": f"http-replay-{index + 1}",
                "records": chunk,
                "replay_group": "http-group",
                "replay_group_chunk": index,
                "replay_group_chunk_count": len(chunks),
                "replay_group_final": index == len(chunks) - 1,
            }
            status, response = self.dispatcher.dispatch(
                "POST", "/api/v1/beds/commit", json.dumps(body).encode()
            )
            self.assertEqual(status, 200)
            if index < len(chunks) - 1:
                self.assertFalse(response["committed"])
            else:
                final = response
        assert final is not None
        self.assertEqual(final["weights"], whole["weights"])
        self.assertEqual(final["bias"], whole["bias"])
        self.assertEqual(final["readout_digest"], whole["readout_digest"])

    def test_http_quorum_hold_returns_200_with_reason(self) -> None:
        records = [r.to_dict() for r in _healthy_beds("TRAIN-Q", (1, 2)) + _coked_beds("TRAIN-X", (5, 6, 7, 8))]
        status, response = self.dispatcher.dispatch(
            "POST", "/api/v1/beds/commit",
            json.dumps({"batch_key": "http-hold", "records": records}).encode(),
        )
        self.assertEqual(status, 200)
        self.assertEqual(response["decision"], DECISION_QUORUM_HOLD)
        self.assertEqual(response["decision_code"], CODE_QUORUM_INSUFFICIENT)
        self.assertFalse(response["model_updated"])
        self.assertTrue(response["decision_reason"])


class TestCokingReplayScenarioCliAndBudget(unittest.TestCase):
    def test_bench_scenario_report_passes_with_exact_parity(self) -> None:
        report = HydroReplayBenchmarker().run_coking_replay(seed=2611, chunk_size=4, items=60, batches=6)
        self.assertTrue(report.all_passed, msg=[c.detail for c in report.checks if not c.passed])
        self.assertTrue(report.split_matches_whole)
        self.assertEqual(report.max_weight_diff, Decimal("0"))
        self.assertEqual(report.max_prediction_diff, Decimal("0"))
        self.assertTrue(report.contaminated_weights_match_reference)
        self.assertTrue(report.rollback_cleared_quarantine)
        self.assertEqual(report.quorum_hold_decision, DECISION_QUORUM_HOLD)
        self.assertTrue(report.quorum_hold_model_frozen)
        self.assertTrue(report.quorum_recovery_released)
        self.assertTrue(report.quorum_override_released)
        self.assertTrue(report.perf_within_budget)
        self.assertGreaterEqual(len(report.checks), 8)

    def test_cli_coking_replay_command_outputs_passing_json(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli_main(["coking-replay", "--items", "60", "--batches", "6"])
        self.assertEqual(code, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["command"], "coking-replay")
        self.assertTrue(data["all_passed"])
        self.assertTrue(data["split_matches_whole"])
        self.assertEqual(data["max_weight_diff"], "0E-11")

    def test_full_load_benchmark_stays_within_status_quo_budget(self) -> None:
        report = HydroReplayBenchmarker().run_memory_benchmark(items=300, batches=15, seed=42)
        self.assertLessEqual(report.elapsed_ms, FULL_LOAD_ELAPSED_BUDGET_MS)
        self.assertLessEqual(report.peak_memory_kib, FULL_LOAD_PEAK_MEMORY_BUDGET_KIB)
        self.assertGreater(report.throughput_items_per_sec, 0.0)

    def test_config_defaults_expose_quorum_threshold(self) -> None:
        cfg = PipelineConfig.from_json_file()
        self.assertEqual(cfg.min_healthy_beds, 3)


if __name__ == "__main__":
    unittest.main()
