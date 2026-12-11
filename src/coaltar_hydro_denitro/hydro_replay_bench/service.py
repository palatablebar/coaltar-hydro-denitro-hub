"""Six-mode parity engine, fault-replay suite, and O(N) memory benchmark service."""

from __future__ import annotations

import math
import random
import time
import tracemalloc
from decimal import Decimal
from typing import Sequence

from ..bed_ckpt_ledger.contracts import BatchKeyConflictError, GenerationConflictError
from ..bed_ckpt_ledger.service import BedCheckpointLedger
from ..catalyst_bed_slice.contracts import BedSlicePolicy, BedTelemetrySample
from ..catalyst_bed_slice.service import CatalystBedSlicer
from ..coking_drift_gate.service import CokingDriftGate
from ..denitro_scale_norm.service import DenitroScaleNormalizer
from ..hydro_grad_accum.service import HydroGradientAccumulator
from ..reactor_shard_fold.service import ReactorShardFolder
from .contracts import (
    CokingReplayReport,
    FaultReplayReport,
    FaultScenarioCheck,
    MemoryBenchReport,
    ModeParityOutcome,
    SixModeParityReport,
)


# Full-load (README/CLI default: 300 items / 15 batches) resource baseline measured
# on the standard-library snapshot environment with `bench --items 300 --batches 15`:
# ~106-113 ms wall time and ~148 KiB tracemalloc peak inside the benchmark window.
# The budgets below are the regression ceilings ("上限以现状为准") with headroom for
# slower CI hosts while still catching O(N^2) time or memory blow-ups.
FULL_LOAD_BASELINE_ELAPSED_MS = 113.0
FULL_LOAD_BASELINE_PEAK_MEMORY_KIB = 148.1
FULL_LOAD_ELAPSED_BUDGET_MS = 2000.0
FULL_LOAD_PEAK_MEMORY_BUDGET_KIB = 4096.0


class HydroReplayBenchmarker:
    """Verifies six-mode algebraic parity, rollback fencing, and bounded memory scaling."""

    def __init__(self, quantize_decimals: int = 11) -> None:
        self._quantize_decimals = quantize_decimals
        self._slicer = CatalystBedSlicer()

    def generate_synthetic_bed_samples(
        self,
        count: int = 24,
        seed: int = 42,
        base_temp_offset: float = 0.0,
    ) -> tuple[BedTelemetrySample, ...]:
        """Generate deterministic coal tar hydrocracking catalyst bed observations."""
        rng = random.Random(seed)
        trains = ("TRAIN-A", "TRAIN-B")
        samples: list[BedTelemetrySample] = []
        for idx in range(count):
            tier = (idx % 4) + 1
            h2_mpa = round(14.2 + rng.uniform(-0.8, 1.4), 4)
            lhsv = round(0.55 + rng.uniform(-0.12, 0.25), 4)
            rate = max(
                0.70,
                min(0.99, round(0.91 + 0.012 * (h2_mpa - 14.5) - 0.06 * (lhsv - 0.6) + rng.uniform(-0.015, 0.015), 5)),
            )
            samples.append(
                BedTelemetrySample(
                    reactor_train=trains[idx % 2],
                    bed_tier=tier,
                    sample_seq=idx + 1,
                    run_cycle_hour=round(12.0 + idx * 4.5, 3),
                    bed_temp_c=round(388.0 + tier * 3.2 + rng.uniform(-2.5, 2.5) + base_temp_offset, 4),
                    h2_partial_mpa=h2_mpa,
                    lhsv_per_hr=lhsv,
                    feed_nitrogen_ppm=round(4200.0 + rng.uniform(-750.0, 1250.0), 3),
                    observed_denitro_rate=rate,
                    is_bypassed=False,
                    sample_weight=round(1.0 + (idx % 3) * 0.25, 2),
                )
            )
        return tuple(samples)

    def _run_chunked_pipeline(
        self,
        chunks: Sequence[Sequence[BedTelemetrySample]],
    ) -> tuple[int, str, Decimal, tuple[Decimal, Decimal, Decimal, Decimal], Decimal]:
        scaler = DenitroScaleNormalizer(quantize_decimals=self._quantize_decimals)
        filtered: list[tuple[BedTelemetrySample, ...]] = []
        for chunk in chunks:
            sliced = self._slicer.intake_and_filter(chunk, BedSlicePolicy(cutoff_cycle_hour=None))
            filtered.append(sliced.active_samples)
            scaler.update(sliced.active_samples)
        folder = ReactorShardFolder(quantize_decimals=self._quantize_decimals)
        grad = HydroGradientAccumulator()
        for active_chunk in filtered:
            if not active_chunk:
                continue
            scaled = scaler.transform_samples(active_chunk)
            folder.accumulate(scaled)
            grad.stage_micro_batch(scaled)
        readout = folder.quantize_readout()
        receipt = grad.finalize_step()
        return readout.active_count, readout.readout_digest, readout.mean_target, receipt.weights, receipt.bias

    def run_six_mode_parity(
        self,
        samples: Sequence[BedTelemetrySample] | None = None,
        batch_size: int = 3,
        num_shards: int = 4,
        seed: int = 2026,
    ) -> SixModeParityReport:
        base = tuple(samples) if samples is not None else self.generate_synthetic_bed_samples(18, seed=seed)
        shuffled = list(base)
        random.Random(seed).shuffle(shuffled)
        shards = self._slicer.split_into_shards(base, num_shards=num_shards)
        padded = self._slicer.inject_bypassed_padding(base, pad_every=2)
        plans: list[tuple[str, Sequence[Sequence[BedTelemetrySample]]]] = [
            ("single_item", self._slicer.slice_micro_batches(base, 1)),
            ("micro_batch", self._slicer.slice_micro_batches(base, max(2, batch_size))),
            ("full_batch", (base,)),
            ("shuffled", self._slicer.slice_micro_batches(shuffled, max(2, batch_size))),
            ("sharded", tuple(s.samples for s in shards)),
            ("padded", self._slicer.slice_micro_batches(padded, max(2, batch_size + 1))),
        ]
        results = [(name, self._run_chunked_pipeline(plan)) for name, plan in plans]
        ref_count, ref_digest, ref_t, ref_w, ref_b = results[0][1]
        outcomes: list[ModeParityOutcome] = []
        max_diff = Decimal("0")
        identical = True
        for name, (cnt, digest, mean_t, weights, bias) in results:
            mode_diff = max([abs(mean_t - ref_t), abs(bias - ref_b), *(abs(weights[i] - ref_w[i]) for i in range(4))])
            max_diff = max(max_diff, mode_diff)
            if cnt != ref_count or digest != ref_digest or mode_diff != Decimal("0"):
                identical = False
            outcomes.append(ModeParityOutcome(name, cnt, digest, mean_t, weights, bias, mode_diff))
        return SixModeParityReport(identical, max_diff, ref_digest, tuple(outcomes))

    def _verify_ledger_faults(self, part_a: Sequence[BedTelemetrySample]) -> tuple[FaultScenarioCheck, FaultScenarioCheck]:
        ledger = BedCheckpointLedger(":memory:")
        try:
            sc, fd, gr, dg = DenitroScaleNormalizer(), ReactorShardFolder(), HydroGradientAccumulator(), CokingDriftGate()
            ledger.ensure_genesis_generation(sc.export_snapshot(), fd.export_snapshot(), gr.export_snapshot(), dg.export_snapshot())
            sc.update(part_a, expected_generation=0, next_generation=1)
            scaled_a = sc.transform_samples(part_a)
            fd.accumulate(scaled_a, expected_generation=0, next_generation=1)
            gr.stage_micro_batch(scaled_a, expected_generation=0)
            gr.finalize_step(expected_generation=0, next_generation=1)
            dg.evaluate_batch(part_a, fd.quantize_readout(), expected_generation=0, next_generation=1)

            snaps = (sc.export_snapshot(), fd.export_snapshot(), gr.export_snapshot(), dg.export_snapshot())
            rec1 = ledger.commit_generation("batch-1", "hash-a", 0, 1, len(part_a), *snaps, {"ok": True})
            rep = ledger.commit_generation("batch-1", "hash-a", 0, 1, len(part_a), *snaps, {"ok": True})
            conflict = False
            try:
                ledger.commit_generation("batch-1", "hash-bad", 1, 2, 1, *snaps, {})
            except BatchKeyConflictError:
                conflict = True
            chk_idem = FaultScenarioCheck(
                "idempotent_replay_and_conflict",
                (not rec1.replayed and rep.replayed and conflict),
                f"gen={rec1.generation_id} replayed={rep.replayed} conflict={conflict}",
            )

            gr.stage_micro_batch(scaled_a, expected_generation=1)
            rb = ledger.rollback_to_generation(target_generation=0, expected_generation=1)
            sc.restore_snapshot(rb.scaler_snapshot, rb.generation_id)
            fd.restore_snapshot(rb.fold_snapshot, rb.generation_id)
            gr.restore_snapshot(rb.optimizer_snapshot, rb.generation_id)
            dg.restore_snapshot(rb.drift_snapshot, rb.generation_id)
            fenced = False
            try:
                ledger.commit_generation("batch-stale", "h-stale", 1, 2, 1, *snaps, {})
            except GenerationConflictError:
                fenced = True
            wipe_ok = gr.staged_buffer.staged_count == 0 and sc.state.active_count == 0 and fd.state.active_count == 0 and fenced
            chk_rb = FaultScenarioCheck(
                "staged_wipe_and_rollback_fencing",
                wipe_ok,
                f"fenced_gen={rb.generation_id} staged={gr.staged_buffer.staged_count} stale_blocked={fenced}",
            )
            return chk_idem, chk_rb
        finally:
            ledger.close()

    def run_fault_replay(self, samples: Sequence[BedTelemetrySample] | None = None) -> FaultReplayReport:
        dataset = tuple(samples) if samples is not None else self.generate_synthetic_bed_samples(16, seed=77)
        parity = self.run_six_mode_parity(dataset, batch_size=3, num_shards=4, seed=77)
        checks: list[FaultScenarioCheck] = [
            FaultScenarioCheck(
                "six_mode_parity",
                parity.all_modes_identical and parity.max_abs_diff == Decimal("0"),
                f"digest={parity.reference_digest[:12]} max_diff={parity.max_abs_diff}",
            )
        ]

        sc_p, sc_s = DenitroScaleNormalizer(), DenitroScaleNormalizer()
        sc_p.update(self.generate_synthetic_bed_samples(12, seed=19, base_temp_offset=0.0))
        sc_s.update(self.generate_synthetic_bed_samples(12, seed=19, base_temp_offset=1.0e7))
        vp, vs = sc_p.snapshot_stats()[0].variance, sc_s.snapshot_stats()[0].variance
        checks.append(FaultScenarioCheck("large_offset_shift_invariance", vp == vs and vp > Decimal("0"), f"plain_var={vp} shifted_var={vs}"))

        part_a, part_b = dataset[:10], dataset[10:14]
        sc_ref, sc_ret = DenitroScaleNormalizer(), DenitroScaleNormalizer()
        sc_ref.update(part_a)
        sc_ret.update(part_a)
        sc_ret.update(part_b)
        sc_ret.retract_samples(part_b)
        f_ref, f_ret = ReactorShardFolder(), ReactorShardFolder()
        f_ref.accumulate(sc_ref.transform_samples(part_a))
        f_ret.accumulate(sc_ret.transform_samples(part_a))
        scaled_b = sc_ret.transform_samples(part_b)
        f_ret.accumulate(scaled_b)
        f_ret.apply_retraction(scaled_b)
        checks.append(
            FaultScenarioCheck(
                "late_bed_retraction_equivalence",
                f_ref.quantize_readout().readout_digest == f_ret.quantize_readout().readout_digest,
                f"ref_digest={f_ref.quantize_readout().readout_digest[:12]}",
            )
        )

        checks.extend(self._verify_ledger_faults(part_a))

        gate = CokingDriftGate()
        hi = gate.normalize_bed_weights({"TRAIN-A:B1": 1200.0, "TRAIN-A:B2": 1199.0})
        lo = gate.normalize_bed_weights({"TRAIN-A:B1": -1200.0, "TRAIN-A:B2": -1201.0})
        safe = all(math.isfinite(v) for v in (*hi.values(), *lo.values())) and abs(sum(hi.values()) - 1.0) < 1e-6 and abs(sum(lo.values()) - 1.0) < 1e-6
        checks.append(FaultScenarioCheck("extreme_score_normalization_safety", safe, f"hi_sum={sum(hi.values()):.6f} lo_sum={sum(lo.values()):.6f}"))
        return FaultReplayReport(all(c.passed for c in checks), parity.all_modes_identical, tuple(checks))

    def run_memory_benchmark(self, items: int = 300, batches: int = 15, seed: int = 42) -> MemoryBenchReport:
        if items <= 0 or batches <= 0:
            raise ValueError("items and batches must be positive")
        batch_size = max(1, (items + batches - 1) // batches)
        chunks = self._slicer.slice_micro_batches(self.generate_synthetic_bed_samples(items, seed=seed), batch_size)
        tracemalloc.start()
        try:
            scaler, folder, grad = DenitroScaleNormalizer(self._quantize_decimals), ReactorShardFolder(self._quantize_decimals), HydroGradientAccumulator()
            latencies: list[float] = []
            t0 = time.perf_counter()
            for chunk in chunks:
                bt0 = time.perf_counter()
                sliced = self._slicer.intake_and_filter(chunk, BedSlicePolicy(cutoff_cycle_hour=None))
                scaler.update(sliced.active_samples)
                scaled = scaler.transform_samples(sliced.active_samples)
                folder.accumulate(scaled)
                grad.stage_micro_batch(scaled)
                grad.finalize_step()
                latencies.append((time.perf_counter() - bt0) * 1000.0)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            readout = folder.quantize_readout()
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        latencies.sort()
        p95_idx = min(len(latencies) - 1, max(0, int(math.ceil(0.95 * len(latencies))) - 1))
        throughput = items / (elapsed_ms / 1000.0) if elapsed_ms > 0 else float(items)
        return MemoryBenchReport(items, len(chunks), elapsed_ms, throughput, latencies[p95_idx], peak_bytes / 1024.0, peak_bytes / float(items), readout.readout_digest)

    def generate_coking_replay_samples(
        self,
        seed: int = 2611,
        h2_offset_mpa: float = 5.0,
        constant_lhsv: float = 0.6,
        include_coked_bottom: bool = True,
    ) -> tuple[BedTelemetrySample, ...]:
        """Build the fault replay corpus: five healthy beds (one train carries a
        large hydrogen-partial-pressure offset, LHSV is constant) plus a severely
        coked bottom-tier bed with elevated temperature and collapsed denitration."""
        rng = random.Random(seed)
        samples: list[BedTelemetrySample] = []
        seq = 0

        def add(train: str, tier: int, local_seq: int, temp: float, h2: float, rate: float,
                nitrogen: float = 4300.0, weight: float = 1.0) -> None:
            nonlocal seq
            seq += 1
            samples.append(
                BedTelemetrySample(
                    reactor_train=train,
                    bed_tier=tier,
                    sample_seq=local_seq,
                    run_cycle_hour=round(12.0 + seq * 4.0, 3),
                    bed_temp_c=round(temp + rng.uniform(-1.5, 1.5), 4),
                    h2_partial_mpa=round(h2 + rng.uniform(-0.25, 0.25), 4),
                    lhsv_per_hr=constant_lhsv,
                    feed_nitrogen_ppm=round(nitrogen + rng.uniform(-300.0, 300.0), 2),
                    observed_denitro_rate=max(0.0, min(1.0, round(rate + rng.uniform(-0.012, 0.012), 5))),
                    is_bypassed=False,
                    sample_weight=weight,
                )
            )

        # TRAIN-A healthy middle tiers at the nominal ~395 C / 15 MPa envelope.
        for tier, temp0, h20, rate0 in (
            (1, 392.0, 15.0, 0.94),
            (2, 395.0, 14.9, 0.93),
            (3, 398.0, 14.7, 0.92),
        ):
            for local_seq in (1, 2, 3):
                add("TRAIN-A", tier, local_seq, temp0, h20, rate0, weight=1.0 + 0.25 * (local_seq % 2))
        # TRAIN-B healthy beds run with a large H2 partial-pressure offset.
        for tier, temp0, h20, rate0 in (
            (1, 391.0, 15.2 + h2_offset_mpa, 0.95),
            (2, 394.0, 15.0 + h2_offset_mpa, 0.94),
        ):
            for local_seq in (1, 2, 3):
                add("TRAIN-B", tier, local_seq, temp0, h20, rate0)

        if include_coked_bottom:
            # Bottom catalyst bed (TRAIN-A B4): coking -> temperature climbs,
            # hydrogen partial pressure falls, denitrogenation collapses.
            for local_seq, (temp, h2, rate) in enumerate(
                ((458.0, 9.4, 0.30), (462.0, 9.1, 0.27), (465.0, 8.8, 0.24)), start=1
            ):
                add("TRAIN-A", 4, local_seq, temp, h2, rate, nitrogen=5200.0, weight=1.25)
        return tuple(samples)

    @staticmethod
    def _decimal_tuple(values: Sequence[str]) -> tuple[Decimal, ...]:
        return tuple(Decimal(v) for v in values)

    def run_coking_replay(
        self,
        seed: int = 2611,
        chunk_size: int = 4,
        items: int = 300,
        batches: int = 15,
        h2_offset_mpa: float = 5.0,
    ) -> CokingReplayReport:
        """Execute the coking-gated rollback replay acceptance ritual.

        Compares one whole-batch commit against partitioned replay submitted through
        the same ``POST /api/v1/beds/commit`` surface (replay-group semantics) after
        rollback, verifies the coked bed never reaches the persisted weights, and
        exercises the healthy-bed quorum adjudication receipt plus the full-load
        time/memory budgets.
        """
        from ..pipeline import HydroDenitroPipeline, PipelineConfig

        corpus = self.generate_coking_replay_samples(seed=seed, h2_offset_mpa=h2_offset_mpa)
        healthy_samples = tuple(row for row in corpus if row.bed_key != "TRAIN-A:B4")
        bottom_key = "TRAIN-A:B4"
        checks: list[FaultScenarioCheck] = []

        def check(name: str, passed: bool, detail: str) -> None:
            checks.append(FaultScenarioCheck(name, bool(passed), detail))

        # ---- Reference topology: one whole-batch commit of the full corpus ----
        whole_pipeline = HydroDenitroPipeline(PipelineConfig(db_path=":memory:"))
        try:
            whole = whole_pipeline.commit_batch("coking-replay-whole", list(corpus))
            whole_w = self._decimal_tuple(whole["weights"])
            whole_b = Decimal(whole["bias"])
            whole_digest = whole["readout_digest"]
            whole_pred = [Decimal(v) for v in whole_pipeline.predict_samples(healthy_samples)]
            whole_ledger_weights = whole_pipeline.ledger.get_active_generation().optimizer_snapshot["weights"]
            check(
                "coked_bed_quarantined_before_model_step",
                bottom_key in whole["quarantined_beds"] and whole["decision"] == "released"
                and bottom_key in whole["excluded_bed_keys"],
                f"quarantined={whole['quarantined_beds']} decision={whole['decision']}",
            )
            check(
                "persisted_ledger_weights_match_gated_receipt",
                list(whole_ledger_weights) == whole["weights"],
                f"ledger_gen={whole['generation_id']} weights={whole['weights']}",
            )

            # ---- Split topology: contaminated ingest -> rollback -> grouped replay ----
            split_pipeline = HydroDenitroPipeline(PipelineConfig(db_path=":memory:"))
            try:
                contaminated = split_pipeline.commit_batch("coking-fault-ingest", list(corpus))
                contaminated_ledger = split_pipeline.ledger.get_active_generation()
                contaminated_unbiased = (
                    list(contaminated_ledger.optimizer_snapshot["weights"]) == whole["weights"]
                    and str(contaminated_ledger.optimizer_snapshot["bias"]) == whole["bias"]
                    and contaminated["decision"] == "released"
                    and bottom_key in contaminated["quarantined_beds"]
                )
                check(
                    "coked_ingest_does_not_bias_disk_weights",
                    contaminated_unbiased,
                    f"contaminated_decision={contaminated['decision']} "
                    f"weights={contaminated['weights']} ref={whole['weights']}",
                )

                rollback = split_pipeline.rollback_to_generation(
                    target_generation=0, expected_generation=contaminated["generation_id"]
                )
                rb_gen = int(rollback["generation_id"])
                rb_cleared = rollback["quarantined_beds"] == [] and rollback["weights"] == [
                    "0E-11", "0E-11", "0E-11", "0E-11"
                ] and rollback["bias"] == "0.85000000000"
                check(
                    "rollback_restores_clean_genesis_fence",
                    rb_cleared,
                    f"fenced_gen={rb_gen} quarantined={rollback['quarantined_beds']} "
                    f"bias={rollback['bias']}",
                )

                replay = split_pipeline.replay_corpus(
                    corpus,
                    chunk_size=chunk_size,
                    group_key="coking-replay-group",
                    batch_key_prefix="coking-replay-chunk",
                )
                final = replay["final_receipt"]
                split_w = self._decimal_tuple(final["weights"])
                split_b = Decimal(final["bias"])
                split_digest = final["readout_digest"]
                split_pred = [Decimal(v) for v in split_pipeline.predict_samples(healthy_samples)]

                weight_diffs = [abs(a - b) for a, b in zip(whole_w, split_w)]
                max_weight_diff = max(weight_diffs, default=Decimal("0"))
                pred_diffs = [abs(a - b) for a, b in zip(whole_pred, split_pred)]
                max_pred_diff = max(pred_diffs, default=Decimal("0"))
                split_matches = (
                    split_digest == whole_digest
                    and max_weight_diff == Decimal("0")
                    and split_b == whole_b
                    and max_pred_diff == Decimal("0")
                    and final["replay_group_parity"] is True
                    and final["replay_chunk_count"] == replay["chunk_count"]
                )
                check(
                    "rollback_replay_split_matches_whole_exactly",
                    split_matches,
                    f"chunks={replay['chunk_count']} digest={split_digest[:12]} "
                    f"max_w_diff={max_weight_diff} max_pred_diff={max_pred_diff}",
                )
                check(
                    "replay_receipt_carries_adjudication_reason",
                    final["decision"] == "released" and bool(final["decision_reason"])
                    and final["adjudication"]["healthy_bed_count"] == 5,
                    f"decision={final['decision']} reason={final['decision_reason'][:80]}",
                )

                # ---- Quorum adjudication: too few good beds ----
                quorum_pipeline = HydroDenitroPipeline(PipelineConfig(db_path=":memory:"))
                try:
                    base_rows = self._quorum_healthy_beds(train="TRAIN-Q", beds=("B1", "B2", "B3"), seed=11)
                    base = quorum_pipeline.commit_batch("quorum-base", list(base_rows))
                    base_state = quorum_pipeline.get_state()

                    deficient_rows = list(self._quorum_healthy_beds(train="TRAIN-Q", beds=("B1", "B2"), seed=12))
                    deficient_rows += list(
                        self._quorum_coked_beds(train="TRAIN-X", tiers=(5, 6, 7, 8), seed=13)
                    )
                    hold = quorum_pipeline.commit_batch("quorum-deficient", deficient_rows)
                    after_hold = quorum_pipeline.get_state()
                    hold_frozen = (
                        hold["decision"] == "quorum_hold"
                        and hold["decision_code"] == "QUORUM_INSUFFICIENT"
                        and hold["model_updated"] is False
                        and after_hold["weights"] == base_state["weights"]
                        and after_hold["bias"] == base_state["bias"]
                        and hold["adjudication"]["healthy_bed_count"] == 2
                        and len(hold["adjudication"]["reason"]) > 20
                    )
                    check(
                        "sub_quorum_batch_is_held_with_receipt_reason_and_frozen_model",
                        hold_frozen,
                        f"decision={hold['decision']} code={hold['decision_code']} "
                        f"healthy={hold['adjudication']['healthy_bed_count']} reason={hold['decision_reason'][:100]}",
                    )

                    recovery_rows = list(
                        self._quorum_healthy_beds(train="TRAIN-Q", beds=("B1", "B2", "B3", "B4"), seed=14, seq_offset=100)
                    )
                    recovery = quorum_pipeline.commit_batch("quorum-recovery", recovery_rows)
                    after_recovery = quorum_pipeline.get_state()
                    recovery_ok = (
                        recovery["decision"] == "released"
                        and recovery["model_updated"] is True
                        and (after_recovery["weights"] != base_state["weights"]
                             or after_recovery["bias"] != base_state["bias"])
                    )
                    check(
                        "quorum_recovers_and_resumes_model_updates",
                        recovery_ok,
                        f"decision={recovery['decision']} step={recovery['step_index']}",
                    )

                    override_pipeline = HydroDenitroPipeline(PipelineConfig(db_path=":memory:"))
                    try:
                        override_rows = list(self._quorum_healthy_beds(train="TRAIN-Q", beds=("B1", "B2"), seed=12))
                        override_rows += list(self._quorum_coked_beds(train="TRAIN-X", tiers=(5, 6, 7, 8), seed=13))
                        override = override_pipeline.commit_batch(
                            "quorum-override", override_rows, force_release=True
                        )
                        override_state = override_pipeline.get_state()
                        override_ok = (
                            override["decision"] == "released"
                            and override["decision_code"] == "OPERATOR_OVERRIDE"
                            and override["adjudication"]["operator_override"] is True
                            and override_state["weights"] != ["0E-11", "0E-11", "0E-11", "0E-11"]
                        )
                        check(
                            "operator_override_releases_sub_quorum_batch_with_audit",
                            override_ok,
                            f"code={override['decision_code']} weights={override['weights']}",
                        )
                    finally:
                        override_pipeline.close()
                finally:
                    quorum_pipeline.close()

                # ---- Full-load time / memory budget against current baseline ----
                bench_report = self.run_memory_benchmark(items=items, batches=batches, seed=seed)
                perf_ok = (
                    bench_report.elapsed_ms <= FULL_LOAD_ELAPSED_BUDGET_MS
                    and bench_report.peak_memory_kib <= FULL_LOAD_PEAK_MEMORY_BUDGET_KIB
                )
                check(
                    "full_load_time_and_peak_memory_within_status_quo_budget",
                    perf_ok,
                    f"elapsed={bench_report.elapsed_ms:.1f}ms (baseline~{FULL_LOAD_BASELINE_ELAPSED_MS}, "
                    f"cap={FULL_LOAD_ELAPSED_BUDGET_MS}) peak={bench_report.peak_memory_kib:.1f}KiB "
                    f"(baseline~{FULL_LOAD_BASELINE_PEAK_MEMORY_KIB}, cap={FULL_LOAD_PEAK_MEMORY_BUDGET_KIB})",
                )

                all_passed = all(item.passed for item in checks)
                return CokingReplayReport(
                    scenario="coked_bottom_bed_h2_offset_constant_lhsv_rollback_replay",
                    seed=seed,
                    sample_count=len(corpus),
                    healthy_bed_count=5,
                    quarantined_beds=(bottom_key,),
                    chunk_count=replay["chunk_count"],
                    whole_weights=whole_w,
                    whole_bias=whole_b,
                    whole_digest=whole_digest,
                    split_weights=split_w,
                    split_bias=split_b,
                    split_digest=split_digest,
                    max_weight_diff=max_weight_diff,
                    max_prediction_diff=max_pred_diff,
                    split_matches_whole=split_matches,
                    contaminated_decision=contaminated["decision"],
                    contaminated_weights_match_reference=contaminated_unbiased,
                    rollback_generation_id=rb_gen,
                    rollback_cleared_quarantine=rb_cleared,
                    quorum_hold_decision=hold["decision"],
                    quorum_hold_code=hold["decision_code"],
                    quorum_hold_reason=hold["decision_reason"],
                    quorum_hold_model_frozen=hold_frozen,
                    quorum_recovery_released=recovery_ok,
                    quorum_override_released=override_ok,
                    full_load_items=items,
                    full_load_batches=batches,
                    full_load_elapsed_ms=bench_report.elapsed_ms,
                    full_load_peak_memory_kib=bench_report.peak_memory_kib,
                    perf_budget_elapsed_ms=FULL_LOAD_ELAPSED_BUDGET_MS,
                    perf_budget_peak_memory_kib=FULL_LOAD_PEAK_MEMORY_BUDGET_KIB,
                    perf_within_budget=perf_ok,
                    checks=tuple(checks),
                    all_passed=all_passed,
                )
            finally:
                split_pipeline.close()
        finally:
            whole_pipeline.close()

    @staticmethod
    def _quorum_healthy_beds(train: str, beds: Sequence[str], seed: int, seq_offset: int = 0) -> tuple[BedTelemetrySample, ...]:
        """Two nominal observations per named healthy bed."""
        rng = random.Random(seed)
        rows: list[BedTelemetrySample] = []
        for bed_index, bed_name in enumerate(beds):
            tier = int(bed_name.lstrip("B"))
            for local_seq in (1, 2):
                rows.append(
                    BedTelemetrySample(
                        reactor_train=train,
                        bed_tier=tier,
                        sample_seq=seq_offset + local_seq,
                        run_cycle_hour=20.0 + bed_index * 10.0 + local_seq * 2.0,
                        bed_temp_c=round(393.0 + bed_index * 1.5 + rng.uniform(-0.8, 0.8), 4),
                        h2_partial_mpa=round(15.0 + rng.uniform(-0.3, 0.3), 4),
                        lhsv_per_hr=0.6,
                        feed_nitrogen_ppm=4300.0,
                        observed_denitro_rate=round(0.93 + rng.uniform(-0.01, 0.01), 5),
                    )
                )
        return tuple(rows)

    @staticmethod
    def _quorum_coked_beds(train: str, tiers: Sequence[int], seed: int) -> tuple[BedTelemetrySample, ...]:
        """One or two severely coked observations per outlier bed tier."""
        rng = random.Random(seed)
        rows: list[BedTelemetrySample] = []
        for offset, tier in enumerate(tiers):
            for local_seq in (1, 2):
                rows.append(
                    BedTelemetrySample(
                        reactor_train=train,
                        bed_tier=tier,
                        sample_seq=local_seq,
                        run_cycle_hour=30.0 + offset * 10.0 + local_seq * 2.0,
                        bed_temp_c=round(452.0 + offset * 2.0 + rng.uniform(-2.0, 2.0), 4),
                        h2_partial_mpa=round(9.2 + rng.uniform(-0.4, 0.4), 4),
                        lhsv_per_hr=0.6,
                        feed_nitrogen_ppm=5100.0,
                        observed_denitro_rate=round(0.26 + rng.uniform(-0.03, 0.03), 5),
                    )
                )
        return tuple(rows)
