"""End-to-end orchestration pipeline for coal tar hydrocracking denitrogenation."""

from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Mapping, Sequence

from .bed_ckpt_ledger import BedCheckpointLedger, GenerationConflictError
from .catalyst_bed_slice import BedSlicePolicy, BedTelemetrySample, CatalystBedSlicer
from .coking_drift_gate import CokingDriftConfig, CokingDriftGate
from .denitro_scale_norm import DenitroScaleNormalizer
from .hydro_grad_accum import GradAccumConfig, HydroGradientAccumulator
from .reactor_shard_fold import ReactorShardFolder


@dataclass(frozen=True)
class PipelineConfig:
    """Runtime configuration parameters loaded from config/defaults.json."""

    cutoff_cycle_hour: float | None = 720.0
    num_shards: int = 4
    quantize_decimals: int = 11
    base_learning_rate: float = 0.05
    cycle_decay_rate: float = 0.02
    l2_regularization: float = 0.001
    max_grad_norm: float = 2.5
    second_moment_beta: float = 0.9
    damping_epsilon: float = 1e-8
    drift_alert_threshold: float = 0.35
    quarantine_z_threshold: float = 3.5
    min_healthy_beds: int = 3
    coking_temp_baseline_c: float = 395.0
    coking_pressure_baseline_mpa: float = 15.0
    db_path: str = ":memory:"

    @classmethod
    def from_json_file(cls, path: Path | str | None = None) -> "PipelineConfig":
        if path is None:
            candidate = Path(__file__).resolve().parents[2] / "config" / "defaults.json"
            if not candidate.is_file():
                return cls()
            path = candidate
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        fields = {
            "cutoff_cycle_hour": raw.get("cutoff_cycle_hour", 720.0),
            "num_shards": int(raw.get("num_shards", 4)),
            "quantize_decimals": int(raw.get("quantize_decimals", 11)),
            "base_learning_rate": float(raw.get("base_learning_rate", 0.05)),
            "cycle_decay_rate": float(raw.get("cycle_decay_rate", 0.02)),
            "l2_regularization": float(raw.get("l2_regularization", 0.001)),
            "max_grad_norm": float(raw.get("max_grad_norm", 2.5)),
            "second_moment_beta": float(raw.get("second_moment_beta", 0.9)),
            "damping_epsilon": float(raw.get("damping_epsilon", 1e-8)),
            "drift_alert_threshold": float(raw.get("drift_alert_threshold", 0.35)),
            "quarantine_z_threshold": float(raw.get("quarantine_z_threshold", 3.5)),
            "min_healthy_beds": int(raw.get("min_healthy_beds", 3)),
            "coking_temp_baseline_c": float(raw.get("coking_temp_baseline_c", 395.0)),
            "coking_pressure_baseline_mpa": float(raw.get("coking_pressure_baseline_mpa", 15.0)),
            "db_path": str(raw.get("db_path", ":memory:")),
        }
        return cls(**fields)


def _payload_hash(records: Sequence[BedTelemetrySample | Mapping[str, object]], cutoff: float | None) -> str:
    canonical = [item.to_dict() if isinstance(item, BedTelemetrySample) else dict(item) for item in records]
    blob = json.dumps({"cutoff": cutoff, "records": canonical}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


@dataclass
class _ReplayChunk:
    """One canonically sliced chunk staged inside a replay group."""

    batch_key: str
    active_samples: tuple[BedTelemetrySample, ...]
    bypassed_count: int
    non_finite_count: int
    future_window_count: int


@dataclass
class _ReplayGroupState:
    """In-process accumulation of the partitions of one parity-replay corpus."""

    group_key: str
    expected_generation: int
    cutoff_cycle_hour: float | None
    chunks: list[_ReplayChunk] = field(default_factory=list)


class HydroDenitroPipeline:
    """Coordinates intake, scaling, rational folding, gradient steps, drift gating, and ledgering."""

    def __init__(self, config: PipelineConfig | None = None) -> None:
        cfg = config or PipelineConfig()
        self._config = cfg
        self._lock = threading.RLock()
        self._slicer = CatalystBedSlicer(BedSlicePolicy(cutoff_cycle_hour=cfg.cutoff_cycle_hour, num_shards=cfg.num_shards))
        self._scaler = DenitroScaleNormalizer(quantize_decimals=cfg.quantize_decimals)
        self._folder = ReactorShardFolder(quantize_decimals=cfg.quantize_decimals)
        self._grad = HydroGradientAccumulator(
            GradAccumConfig(
                Decimal(str(cfg.base_learning_rate)), Decimal(str(cfg.cycle_decay_rate)),
                Decimal(str(cfg.l2_regularization)), Decimal(str(cfg.max_grad_norm)),
                Decimal(str(cfg.second_moment_beta)), Decimal(str(cfg.damping_epsilon)),
                cfg.quantize_decimals,
            )
        )
        self._drift = CokingDriftGate(
            CokingDriftConfig(
                cfg.drift_alert_threshold, cfg.quarantine_z_threshold,
                cfg.coking_temp_baseline_c, cfg.coking_pressure_baseline_mpa,
                min_healthy_beds=cfg.min_healthy_beds,
            )
        )
        self._ledger = BedCheckpointLedger(cfg.db_path)
        self._replay_groups: dict[str, _ReplayGroupState] = {}
        self._last_adjudication: dict[str, object] | None = None
        active = self._ledger.ensure_genesis_generation(*self._snapshots())
        self._sync_modules(active)

    @property
    def ledger(self) -> BedCheckpointLedger:
        return self._ledger

    @property
    def config(self) -> PipelineConfig:
        return self._config

    def close(self) -> None:
        with self._lock:
            self._ledger.close()

    def __enter__(self) -> "HydroDenitroPipeline":
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def _snapshots(self) -> tuple[dict[str, object], dict[str, object], dict[str, object], dict[str, object]]:
        return (
            self._scaler.export_snapshot(), self._folder.export_snapshot(),
            self._grad.export_snapshot(), self._drift.export_snapshot(),
        )

    def _sync_modules(self, record: object) -> None:
        gen_id = record.generation_id
        self._scaler.restore_snapshot(record.scaler_snapshot, gen_id)
        self._folder.restore_snapshot(record.fold_snapshot, gen_id)
        self._grad.restore_snapshot(record.optimizer_snapshot, gen_id)
        self._drift.restore_snapshot(record.drift_snapshot, gen_id)

    def stage_uncommitted_micro_batch(
        self,
        raw_records: Sequence[BedTelemetrySample | Mapping[str, object]],
        expected_generation: int | None = None,
        cutoff_cycle_hour: float | None = None,
    ) -> int:
        with self._lock:
            active = self._ledger.get_active_generation()
            exp_gen = active.generation_id if expected_generation is None else expected_generation
            if exp_gen != active.generation_id:
                raise GenerationConflictError(f"Staging failed: expected {exp_gen}, active {active.generation_id}")
            eff_cutoff = self._config.cutoff_cycle_hour if cutoff_cycle_hour is None else cutoff_cycle_hour
            sliced = self._slicer.intake_and_filter(raw_records, BedSlicePolicy(eff_cutoff, self._config.num_shards))
            return self._grad.stage_micro_batch(self._scaler.transform_samples(sliced.active_samples), exp_gen).staged_count

    def commit_batch(
        self,
        batch_key: str,
        raw_records: Sequence[BedTelemetrySample | Mapping[str, object]],
        expected_generation: int | None = None,
        cutoff_cycle_hour: float | None = None,
        *,
        replay_group: str | None = None,
        replay_group_chunk: int | None = None,
        replay_group_chunk_count: int | None = None,
        replay_group_final: bool = False,
        min_healthy_beds: int | None = None,
        force_release: bool = False,
    ) -> dict[str, object]:
        """Validate, gate coking, adjudicate quorum, scale/fold/step, and persist a receipt.

        The legacy one-batch-one-commit path applies one canonical reduction to the
        submitted batch. When ``replay_group`` is supplied, partitions of one logical
        replay corpus are staged through this same bed-submission entry point; the
        final partition (``replay_group_final=True``) reduces the whole corpus with
        the identical canonical kernel as a single whole-batch commit, so split and
        whole replays yield bit-identical weights, digests, and predictions.
        """
        if not batch_key or not batch_key.strip():
            raise ValueError("batch_key must be non-empty")
        with self._lock:
            eff_cutoff = self._config.cutoff_cycle_hour if cutoff_cycle_hour is None else cutoff_cycle_hour

            if replay_group is not None:
                return self._commit_replay_group(
                    replay_group=replay_group,
                    batch_key=batch_key,
                    raw_records=raw_records,
                    expected_generation=expected_generation,
                    eff_cutoff=eff_cutoff,
                    chunk_index=replay_group_chunk,
                    chunk_count=replay_group_chunk_count,
                    is_final=bool(replay_group_final),
                    min_healthy_beds=min_healthy_beds,
                    force_release=force_release,
                )

            p_hash = _payload_hash(raw_records, eff_cutoff)
            replayed = self._ledger.check_batch_idempotency(batch_key, p_hash)
            if replayed is not None:
                return {**replayed.response_payload, "replayed": True}

            active = self._ledger.get_active_generation()
            exp_gen = active.generation_id if expected_generation is None else expected_generation
            if exp_gen != active.generation_id:
                raise GenerationConflictError(f"Optimistic lock failed: expected {exp_gen}, active {active.generation_id}")

            sliced = self._slicer.intake_and_filter(raw_records, BedSlicePolicy(eff_cutoff, self._config.num_shards))
            if not sliced.active_samples:
                raise ValueError("No valid active catalyst bed samples remained after intake filtering")

            return self._commit_sliced(
                batch_key=batch_key,
                p_hash=p_hash,
                exp_gen=exp_gen,
                sliced=sliced,
                min_healthy_beds=min_healthy_beds,
                force_release=force_release,
            )

    def _commit_replay_group(
        self,
        *,
        replay_group: str,
        batch_key: str,
        raw_records: Sequence[BedTelemetrySample | Mapping[str, object]],
        expected_generation: int | None,
        eff_cutoff: float | None,
        chunk_index: int | None,
        chunk_count: int | None,
        is_final: bool,
        min_healthy_beds: int | None,
        force_release: bool,
    ) -> dict[str, object]:
        active = self._ledger.get_active_generation()
        exp_gen = active.generation_id if expected_generation is None else expected_generation
        if exp_gen != active.generation_id:
            raise GenerationConflictError(f"Replay group lock failed: expected {exp_gen}, active {active.generation_id}")

        sliced = self._slicer.intake_and_filter(raw_records, BedSlicePolicy(eff_cutoff, self._config.num_shards))
        if not sliced.active_samples:
            raise ValueError("No valid active catalyst bed samples remained after intake filtering")

        group = self._replay_groups.get(replay_group)
        if group is None:
            group = _ReplayGroupState(group_key=replay_group, expected_generation=exp_gen, cutoff_cycle_hour=eff_cutoff)
            self._replay_groups[replay_group] = group
        if group.expected_generation != exp_gen:
            raise GenerationConflictError(
                f"Replay group '{replay_group}' spans generations {group.expected_generation} and {exp_gen}; "
                "roll back or finalize the group before replaying"
            )

        idx = len(group.chunks) if chunk_index is None else int(chunk_index)
        group.chunks.append(
            _ReplayChunk(
                batch_key=batch_key,
                active_samples=sliced.active_samples,
                bypassed_count=sliced.bypassed_count,
                non_finite_count=sliced.non_finite_count,
                future_window_count=sliced.future_window_count,
            )
        )
        staging_receipt = {
            "batch_key": batch_key,
            "replayed": False,
            "committed": False,
            "decision": "replay_group_staging",
            "replay_group": replay_group,
            "group_chunk_index": idx,
            "group_chunk_count": int(chunk_count) if chunk_count is not None else len(group.chunks),
            "group_chunks_received": len(group.chunks),
            "active_samples_in_chunk": len(sliced.active_samples),
            "bypassed_ignored": sliced.bypassed_count,
            "non_finite_rejected": sliced.non_finite_count,
            "future_window_excluded": sliced.future_window_count,
        }
        if not is_final:
            return staging_receipt

        chunks = group.chunks
        self._replay_groups.pop(replay_group, None)
        union_samples = tuple(sample for chunk in chunks for sample in chunk.active_samples)
        union_slice = self._slicer.intake_and_filter(
            union_samples, BedSlicePolicy(eff_cutoff, self._config.num_shards)
        )
        chunk_keys = [chunk.batch_key for chunk in chunks]
        group_hash = _payload_hash(union_slice.active_samples, eff_cutoff)
        receipt = self._commit_sliced(
            batch_key=batch_key,
            p_hash=group_hash,
            exp_gen=exp_gen,
            sliced=union_slice,
            min_healthy_beds=min_healthy_beds,
            force_release=force_release,
            group_meta={
                "replay_group": replay_group,
                "replay_chunk_keys": chunk_keys,
                "replay_chunk_count": len(chunks),
                "replay_group_parity": True,
            },
        )
        receipt["group_staging"] = [
            {
                "batch_key": chunk.batch_key,
                "active_samples_in_chunk": len(chunk.active_samples),
                "bypassed_ignored": chunk.bypassed_count,
                "non_finite_rejected": chunk.non_finite_count,
                "future_window_excluded": chunk.future_window_count,
            }
            for chunk in chunks
        ]
        return receipt

    def replay_corpus(
        self,
        records: Sequence[BedTelemetrySample | Mapping[str, object]],
        chunk_size: int,
        *,
        group_key: str | None = None,
        batch_key_prefix: str = "replay-chunk",
        expected_generation: int | None = None,
        cutoff_cycle_hour: float | None = None,
        min_healthy_beds: int | None = None,
        force_release: bool = False,
    ) -> dict[str, object]:
        """Submit one logical corpus as canonically sized chunks via the commit interface.

        Every chunk goes through :meth:`commit_batch` with replay-group staging; the
        final chunk performs the single canonical whole-corpus reduction. The returned
        ``final_receipt`` is algebraically identical to a single ``commit_batch`` of
        the same corpus (same gating, scaling, fold, gradient, and quantization).
        """
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        eff_cutoff = self._config.cutoff_cycle_hour if cutoff_cycle_hour is None else cutoff_cycle_hour
        sliced = self._slicer.intake_and_filter(records, BedSlicePolicy(eff_cutoff, self._config.num_shards))
        if not sliced.active_samples:
            raise ValueError("No valid active catalyst bed samples remained after intake filtering")
        chunks = self._slicer.slice_micro_batches(sliced.active_samples, int(chunk_size))
        resolved_group = group_key or f"{batch_key_prefix}-group"
        receipts: list[dict[str, object]] = []
        total = len(chunks)
        for index, chunk in enumerate(chunks):
            key = f"{batch_key_prefix}-{index + 1:02d}"
            receipt = self.commit_batch(
                key,
                list(chunk),
                expected_generation=expected_generation,
                cutoff_cycle_hour=eff_cutoff,
                replay_group=resolved_group,
                replay_group_chunk=index,
                replay_group_chunk_count=total,
                replay_group_final=(index == total - 1),
                min_healthy_beds=min_healthy_beds,
                force_release=force_release,
            )
            receipts.append(receipt)
        return {
            "group_key": resolved_group,
            "chunk_count": total,
            "chunk_receipts": receipts[:-1],
            "final_receipt": receipts[-1],
            "receipts": receipts,
        }

    def predict_samples(
        self,
        samples: Sequence[BedTelemetrySample],
    ) -> tuple[str, ...]:
        """Return quantized model predictions for samples using the active scaler/model."""
        with self._lock:
            scaled = self._scaler.transform_samples(samples)
            return tuple(str(self._grad.predict_rate(item.scaled_features)) for item in scaled)

    def _serialize_bed_statuses(self, drift: object) -> list[dict[str, object]]:
        return [
            {
                "bed_key": status.bed_key,
                "sample_count": status.sample_count,
                "mean_temp_c": status.mean_temp_c,
                "mean_denitro_rate": status.mean_denitro_rate,
                "coking_index": status.coking_index,
                "z_score": status.z_score,
                "quarantined": status.quarantined,
                "normalized_weight": status.normalized_weight,
                "reason": status.reason,
            }
            for status in drift.bed_statuses
        ]

    def _commit_sliced(
        self,
        *,
        batch_key: str,
        p_hash: str,
        exp_gen: int,
        sliced: object,
        min_healthy_beds: int | None,
        force_release: bool,
        group_meta: Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        active = self._ledger.get_active_generation()
        next_gen = exp_gen + 1
        try:
            # Gate coking BEFORE any model-state mutation: the quarantine ruling must
            # decide which samples are allowed to touch the persisted weights.
            pre_readout = self._folder.quantize_readout()
            drift = self._drift.evaluate_batch(
                sliced.active_samples, pre_readout, exp_gen, next_gen
            )
            quarantined_keys = set(drift.quarantined_beds)
            model_samples = tuple(
                sample for sample in sliced.active_samples if sample.bed_key not in quarantined_keys
            )
            excluded_samples = tuple(
                sample for sample in sliced.active_samples if sample.bed_key in quarantined_keys
            )
            required_beds = self._config.min_healthy_beds if min_healthy_beds is None else int(min_healthy_beds)
            ruling = self._drift.adjudicate(
                drift,
                healthy_sample_count=len(model_samples),
                excluded_sample_count=len(excluded_samples),
                required_healthy_beds=required_beds,
                force_release=force_release,
            )
            self._last_adjudication = ruling.to_dict()

            current_readout = self._folder.quantize_readout()
            body: dict[str, object] = {
                "batch_key": batch_key,
                "replayed": False,
                "step_index": self._grad.state.step_index,
                "active_samples_committed": len(sliced.active_samples),
                "model_samples_used": len(model_samples),
                "bypassed_ignored": sliced.bypassed_count,
                "non_finite_rejected": sliced.non_finite_count,
                "future_window_excluded": sliced.future_window_count,
                "excluded_sample_ids": [sample.sample_id for sample in excluded_samples],
                "excluded_bed_keys": sorted({sample.bed_key for sample in excluded_samples}),
                "readout_digest": current_readout.readout_digest,
                "mean_target": str(current_readout.mean_target),
                "weights": [str(w) for w in self._grad.state.weights],
                "bias": str(self._grad.state.bias),
                "mean_loss": None,
                "grad_clipped": False,
                "drift_magnitude": drift.drift_magnitude,
                "drift_alert": drift.drift_alert,
                "quarantined_beds": list(drift.quarantined_beds),
                "bed_statuses": self._serialize_bed_statuses(drift),
                "normalized_weights": dict(drift.normalized_weights),
                "adjudication": ruling.to_dict(),
                "decision": ruling.decision,
                "decision_code": ruling.decision_code,
                "decision_reason": ruling.reason,
                "model_updated": ruling.model_updated,
            }
            if group_meta:
                body.update(dict(group_meta))

            if ruling.model_updated:
                # Coked/quarantined samples never enter the scaler moments, the exact
                # rational fold, the gradient buffer, or the optimizer step.
                self._scaler.update(model_samples, exp_gen, next_gen)
                scaled = self._scaler.transform_samples(model_samples)
                self._folder.accumulate(scaled, exp_gen, next_gen)
                self._grad.stage_micro_batch(scaled, exp_gen)
                step = self._grad.finalize_step(exp_gen, next_gen)
                readout = self._folder.quantize_readout()
                body.update(
                    {
                        "step_index": step.step_index,
                        "readout_digest": readout.readout_digest,
                        "mean_target": str(readout.mean_target),
                        "weights": [str(w) for w in step.weights],
                        "bias": str(step.bias),
                        "mean_loss": str(step.mean_loss),
                        "grad_clipped": step.was_clipped,
                    }
                )
            # A quorum hold persists an audit generation with the drift/quarantine
            # state advanced but the scaler/fold/optimizer snapshots unchanged, so
            # the on-disk model stays at the last quorum-certified weights.

            receipt = self._ledger.commit_generation(
                batch_key,
                p_hash,
                exp_gen,
                body["step_index"],
                len(sliced.active_samples),
                *self._snapshots(),
                body,
            )
            self._sync_modules(self._ledger.get_active_generation())
            return {**receipt.response_payload, "replayed": receipt.replayed}
        except Exception:
            self._sync_modules(active)
            raise

    def retract_samples(
        self,
        retraction_key: str,
        batch_key: str,
        raw_records: Sequence[BedTelemetrySample | Mapping[str, object]],
        reason: str = "late_lab_assay_correction",
        expected_generation: int | None = None,
    ) -> dict[str, object]:
        with self._lock:
            active = self._ledger.get_active_generation()
            exp_gen = active.generation_id if expected_generation is None else expected_generation
            if exp_gen != active.generation_id:
                raise GenerationConflictError(f"Retraction lock failed: expected {exp_gen}, active {active.generation_id}")
            sliced = self._slicer.intake_and_filter(raw_records, BedSlicePolicy(None, self._config.num_shards))
            next_gen = exp_gen + 1
            try:
                scaled_before = self._scaler.transform_samples(sliced.active_samples)
                delta = self._folder.apply_retraction(scaled_before, exp_gen, next_gen)
                self._scaler.retract_samples(sliced.active_samples, exp_gen, next_gen)
                receipt = self._ledger.record_retraction(
                    retraction_key, batch_key, exp_gen, self._grad.state.step_index,
                    delta.retracted_ids, reason, *self._snapshots(),
                )
                self._sync_modules(self._ledger.get_active_generation())
                readout = self._folder.quantize_readout()
                return {
                    "retraction_key": receipt.retraction_key, "batch_key": receipt.batch_key,
                    "generation_id": receipt.generation_id, "retracted_sample_ids": list(receipt.retracted_sample_ids),
                    "reason": receipt.reason, "replayed": receipt.replayed,
                    "remaining_active_count": readout.active_count, "readout_digest": readout.readout_digest,
                }
            except Exception:
                self._sync_modules(active)
                raise

    def rollback_to_generation(self, target_generation: int, expected_generation: int | None = None) -> dict[str, object]:
        with self._lock:
            restored = self._ledger.rollback_to_generation(target_generation, expected_generation)
            self._replay_groups.clear()
            self._last_adjudication = None
            self._sync_modules(restored)
            readout = self._folder.quantize_readout()
            return {
                "generation_id": restored.generation_id,
                "restored_from_generation": restored.restored_from_generation,
                "step_index": restored.step_index,
                "staged_buffer_count": self._grad.staged_buffer.staged_count,
                "active_sample_count": readout.active_count,
                "readout_digest": readout.readout_digest,
                "weights": [str(w) for w in self._grad.state.weights],
                "bias": str(self._grad.state.bias),
                "quarantined_beds": sorted(self._drift.state.quarantined_beds),
            }

    def get_state(self) -> dict[str, object]:
        with self._lock:
            active = self._ledger.get_active_generation()
            readout = self._folder.quantize_readout()
            return {
                "generation_id": active.generation_id,
                "restored_from_generation": active.restored_from_generation,
                "step_index": self._grad.state.step_index,
                "journal_mode": self._ledger.journal_mode,
                "total_generations": len(self._ledger.list_generations()),
                "active_sample_count": readout.active_count,
                "readout_digest": readout.readout_digest,
                "mean_target": str(readout.mean_target),
                "weights": [str(w) for w in self._grad.state.weights],
                "bias": str(self._grad.state.bias),
                "staged_buffer_count": self._grad.staged_buffer.staged_count,
                "drift_magnitude": self._drift.state.last_drift_magnitude,
                "quarantined_beds": sorted(self._drift.state.quarantined_beds),
                "min_healthy_beds": self._config.min_healthy_beds,
                "last_adjudication": self._last_adjudication,
                "feature_stats": [
                    {"feature": s.feature_name, "mean": str(s.mean), "variance": str(s.variance),
                     "std_dev": str(s.std_dev), "fallback": s.scale_fallback_used}
                    for s in self._scaler.snapshot_stats()
                ],
            }
