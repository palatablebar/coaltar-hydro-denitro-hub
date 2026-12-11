"""Data contracts for six-mode parity, fault replay, and memory benchmarking."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal


@dataclass(frozen=True)
class ModeParityOutcome:
    """Numerical output captured for one execution topology."""

    mode_name: str
    active_count: int
    readout_digest: str
    mean_target: Decimal
    weights: tuple[Decimal, Decimal, Decimal, Decimal]
    bias: Decimal
    max_abs_diff: Decimal

    def to_dict(self) -> dict[str, object]:
        """Serialize parity outcome to JSON-ready dictionary."""
        return {
            "mode_name": self.mode_name,
            "active_count": self.active_count,
            "readout_digest": self.readout_digest,
            "mean_target": str(self.mean_target),
            "weights": [str(w) for w in self.weights],
            "bias": str(self.bias),
            "max_abs_diff": str(self.max_abs_diff),
        }


@dataclass(frozen=True)
class SixModeParityReport:
    """Cross-topology numerical equivalence report across six execution modes."""

    all_modes_identical: bool
    max_abs_diff: Decimal
    reference_digest: str
    modes: tuple[ModeParityOutcome, ...]

    def to_dict(self) -> dict[str, object]:
        """Serialize six-mode parity report."""
        return {
            "all_modes_identical": self.all_modes_identical,
            "max_abs_diff": str(self.max_abs_diff),
            "reference_digest": self.reference_digest,
            "modes": [m.to_dict() for m in self.modes],
        }


@dataclass(frozen=True)
class FaultScenarioCheck:
    """Single fault-injection verification result."""

    scenario: str
    passed: bool
    detail: str

    def to_dict(self) -> dict[str, object]:
        """Serialize single fault check."""
        return {
            "scenario": self.scenario,
            "passed": self.passed,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class FaultReplayReport:
    """Aggregated outcome of parity, fencing, retraction, and rollback fault replay."""

    all_passed: bool
    parity_identical: bool
    checks: tuple[FaultScenarioCheck, ...]

    def to_dict(self) -> dict[str, object]:
        """Serialize full fault-replay report."""
        return {
            "all_passed": self.all_passed,
            "parity_identical": self.parity_identical,
            "checks": [c.to_dict() for c in self.checks],
        }


@dataclass(frozen=True)
class MemoryBenchReport:
    """Throughput, P95 latency, and tracemalloc peak memory metrics."""

    items: int
    batches: int
    elapsed_ms: float
    throughput_items_per_sec: float
    p95_batch_latency_ms: float
    peak_memory_kib: float
    bytes_per_item: float
    readout_digest: str

    def to_dict(self) -> dict[str, object]:
        """Serialize benchmark metrics to JSON-ready dictionary."""
        return {
            "items": self.items,
            "batches": self.batches,
            "elapsed_ms": round(self.elapsed_ms, 4),
            "throughput_items_per_sec": round(self.throughput_items_per_sec, 2),
            "p95_batch_latency_ms": round(self.p95_batch_latency_ms, 4),
            "peak_memory_kib": round(self.peak_memory_kib, 3),
            "bytes_per_item": round(self.bytes_per_item, 2),
            "readout_digest": self.readout_digest,
        }


@dataclass(frozen=True)
class CokingReplayReport:
    """End-to-end coking-gated rollback replay, quorum ruling, and perf budget report."""

    scenario: str
    seed: int
    sample_count: int
    healthy_bed_count: int
    quarantined_beds: tuple[str, ...]
    chunk_count: int
    whole_weights: tuple[Decimal, Decimal, Decimal, Decimal]
    whole_bias: Decimal
    whole_digest: str
    split_weights: tuple[Decimal, Decimal, Decimal, Decimal]
    split_bias: Decimal
    split_digest: str
    max_weight_diff: Decimal
    max_prediction_diff: Decimal
    split_matches_whole: bool
    contaminated_decision: str
    contaminated_weights_match_reference: bool
    rollback_generation_id: int | None
    rollback_cleared_quarantine: bool
    quorum_hold_decision: str
    quorum_hold_code: str
    quorum_hold_reason: str
    quorum_hold_model_frozen: bool
    quorum_recovery_released: bool
    quorum_override_released: bool
    full_load_items: int
    full_load_batches: int
    full_load_elapsed_ms: float
    full_load_peak_memory_kib: float
    perf_budget_elapsed_ms: float
    perf_budget_peak_memory_kib: float
    perf_within_budget: bool
    checks: tuple[FaultScenarioCheck, ...]
    all_passed: bool

    def to_dict(self) -> dict[str, object]:
        """Serialize the coking replay report to a JSON-ready dictionary."""
        return {
            "command": "coking-replay",
            "scenario": self.scenario,
            "seed": self.seed,
            "sample_count": self.sample_count,
            "healthy_bed_count": self.healthy_bed_count,
            "quarantined_beds": list(self.quarantined_beds),
            "chunk_count": self.chunk_count,
            "whole": {
                "weights": [str(w) for w in self.whole_weights],
                "bias": str(self.whole_bias),
                "readout_digest": self.whole_digest,
            },
            "split_after_rollback": {
                "weights": [str(w) for w in self.split_weights],
                "bias": str(self.split_bias),
                "readout_digest": self.split_digest,
            },
            "max_weight_diff": str(self.max_weight_diff),
            "max_prediction_diff": str(self.max_prediction_diff),
            "split_matches_whole": self.split_matches_whole,
            "contaminated_decision": self.contaminated_decision,
            "contaminated_weights_match_reference": self.contaminated_weights_match_reference,
            "rollback_generation_id": self.rollback_generation_id,
            "rollback_cleared_quarantine": self.rollback_cleared_quarantine,
            "quorum": {
                "hold_decision": self.quorum_hold_decision,
                "hold_code": self.quorum_hold_code,
                "hold_reason": self.quorum_hold_reason,
                "hold_model_frozen": self.quorum_hold_model_frozen,
                "recovery_released": self.quorum_recovery_released,
                "override_released": self.quorum_override_released,
            },
            "full_load": {
                "items": self.full_load_items,
                "batches": self.full_load_batches,
                "elapsed_ms": round(self.full_load_elapsed_ms, 4),
                "peak_memory_kib": round(self.full_load_peak_memory_kib, 3),
                "budget_elapsed_ms": self.perf_budget_elapsed_ms,
                "budget_peak_memory_kib": self.perf_budget_peak_memory_kib,
                "within_budget": self.perf_within_budget,
            },
            "checks": [c.to_dict() for c in self.checks],
            "all_passed": self.all_passed,
        }
