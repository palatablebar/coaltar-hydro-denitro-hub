"""Data contracts for catalyst coking drift gating and outlier bed quarantine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping


class DriftGateGenerationError(RuntimeError):
    """Raised when drift gate evaluation receives an outdated catalyst generation."""


@dataclass(frozen=True)
class CokingDriftConfig:
    """Thresholds and process baselines for fixed-bed coking drift detection."""

    drift_alert_threshold: float = 0.35
    quarantine_z_threshold: float = 3.5
    coking_temp_baseline_c: float = 395.0
    coking_pressure_baseline_mpa: float = 15.0
    absolute_coking_cutoff: float = 6.5
    min_healthy_beds: int = 3


# Adjudication decision codes emitted on every bed commit receipt.
DECISION_RELEASED = "released"
DECISION_QUORUM_HOLD = "quorum_hold"

CODE_QUORUM_MET = "QUORUM_MET"
CODE_QUORUM_INSUFFICIENT = "QUORUM_INSUFFICIENT"
CODE_NO_HEALTHY_BEDS = "NO_HEALTHY_BEDS"
CODE_OPERATOR_OVERRIDE = "OPERATOR_OVERRIDE"


@dataclass(frozen=True)
class BatchAdjudication:
    """Quorum ruling for one submitted bed batch.

    A ``released`` ruling allows the healthy samples to drive scaling, folding,
    and the optimizer step that is persisted to the ledger. A ``quorum_hold``
    ruling acknowledges and audits the telemetry (including the updated
    quarantine registry) but freezes the persisted model at the last
    quorum-certified checkpoint so a handful of volatile good beds cannot skew
    the weights; scheduling keeps running on the last-good model and the batch
    is routed for review/replay once enough healthy beds arrive.
    """

    decision: str
    decision_code: str
    reason: str
    required_healthy_beds: int
    healthy_bed_count: int
    quarantined_bed_count: int
    healthy_sample_count: int
    excluded_sample_count: int
    model_updated: bool
    operator_override: bool = False

    def to_dict(self) -> dict[str, object]:
        """Serialize the ruling for JSON receipts and SQLite response payloads."""
        return {
            "decision": self.decision,
            "decision_code": self.decision_code,
            "reason": self.reason,
            "required_healthy_beds": self.required_healthy_beds,
            "healthy_bed_count": self.healthy_bed_count,
            "quarantined_bed_count": self.quarantined_bed_count,
            "healthy_sample_count": self.healthy_sample_count,
            "excluded_sample_count": self.excluded_sample_count,
            "model_updated": self.model_updated,
            "operator_override": self.operator_override,
        }


@dataclass(frozen=True)
class BedCokingStatus:
    """Per-bed coking severity score, quarantine flag, and normalized routing weight."""

    bed_key: str
    sample_count: int
    mean_temp_c: float
    mean_denitro_rate: float
    coking_index: float
    z_score: float
    quarantined: bool
    normalized_weight: float
    reason: str


@dataclass(frozen=True)
class DriftGateState:
    """Persisted catalyst-versioned baseline and quarantine registry."""

    generation: int
    baseline_denitro_rate: float | None
    baseline_temp_c: float | None
    quarantined_beds: frozenset[str]
    evaluations_count: int
    last_drift_magnitude: float

    @classmethod
    def initial(cls, generation: int = 0) -> "DriftGateState":
        """Create a fresh drift gate state with no baseline or quarantines."""
        return cls(
            generation=generation,
            baseline_denitro_rate=None,
            baseline_temp_c=None,
            quarantined_beds=frozenset(),
            evaluations_count=0,
            last_drift_magnitude=0.0,
        )

    def to_dict(self) -> dict[str, object]:
        """Serialize drift gate state for checkpoint storage."""
        return {
            "generation": self.generation,
            "baseline_denitro_rate": self.baseline_denitro_rate,
            "baseline_temp_c": self.baseline_temp_c,
            "quarantined_beds": sorted(self.quarantined_beds),
            "evaluations_count": self.evaluations_count,
            "last_drift_magnitude": self.last_drift_magnitude,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "DriftGateState":
        """Restore drift gate state from saved checkpoint JSON."""
        raw_rate = payload["baseline_denitro_rate"]
        raw_temp = payload["baseline_temp_c"]
        return cls(
            generation=int(payload["generation"]),
            baseline_denitro_rate=None if raw_rate is None else float(raw_rate),
            baseline_temp_c=None if raw_temp is None else float(raw_temp),
            quarantined_beds=frozenset(str(b) for b in payload["quarantined_beds"]),
            evaluations_count=int(payload["evaluations_count"]),
            last_drift_magnitude=float(payload["last_drift_magnitude"]),
        )


@dataclass(frozen=True)
class CokingGateReport:
    """Audit output produced after evaluating a committed bed telemetry batch."""

    generation: int
    drift_magnitude: float
    drift_alert: bool
    healthy_bed_count: int
    quarantined_beds: tuple[str, ...]
    bed_statuses: tuple[BedCokingStatus, ...]
    normalized_weights: Mapping[str, float]
