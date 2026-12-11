# Technical Specification: `coaltar_hydro_denitro`

## 1. Input Telemetry Schema

Each catalyst bed observation submitted via CLI, pipeline API, or HTTP `POST /api/v1/beds/commit` contains:

| Field | Type | Constraints |
| --- | --- | --- |
| `reactor_train` | `str` | Non-empty train identifier (e.g. `TRAIN-A`) |
| `bed_tier` | `int` | Non-negative catalyst bed tier index |
| `sample_seq` | `int` | Non-negative monotonic sequence within bed |
| `run_cycle_hour` | `float` | Finite cumulative run-cycle hour; filtered by `<= cutoff_cycle_hour` |
| `bed_temp_c` | `float` | Finite catalyst bed temperature (°C) |
| `h2_partial_mpa` | `float` | Finite hydrogen partial pressure (MPa) |
| `lhsv_per_hr` | `float` | Finite liquid hourly space velocity (h⁻¹) |
| `feed_nitrogen_ppm` | `float` | Finite feedstock nitrogen concentration (ppm) |
| `observed_denitro_rate` | `float` | Finite conversion ratio within `[0.0, 1.0]` |
| `is_bypassed` | `bool` | Optional mask flag (default `false`); bypassed frames are isolated prior to numeric checks |
| `sample_weight` | `float` | Optional positive finite sample weight (default `1.0`) |

Canonical sort key: `(reactor_train, bed_tier, sample_seq)`.

## 2. Numerical Guarantees

- **Quantization Precision**: All quantized feature statistics, fold readouts, and model parameters use 11 decimal places (`ROUND_HALF_EVEN`).
- **Six-Mode Parity**: `single_item`, `micro_batch`, `full_batch`, `shuffled`, `sharded`, and `padded` topologies must yield `max_abs_diff == 0` and identical SHA-256 readout digests.
- **High-Baseline Invariance**: Uniformly shifting process features by `+1e7` or `+1e8` preserves exact variance, standard deviation, and normalized feature values.
- **Empty & Zero-Variance Safety**: Empty beds and constant-feature slices emit `std_dev = 1.0` and zero normalized features without raising division errors.
- **Extreme Score Weight Normalization**: Max-shifted exponential normalization keeps bed routing weights finite and unit-summed across score magnitudes from `-1500.0` to `+1500.0`.
- **Outlier Bed Quarantine**: Beds exceeding `quarantine_z_threshold` or `absolute_coking_cutoff` receive `0.0` routing weight and are excluded from healthy-bed drift averages.
- **Coked-Bed Model Isolation**: The coking gate evaluates every commit before any scaler/fold/optimizer mutation. Samples whose `bed_key` belongs to the post-evaluation quarantine set are excluded from scaling moments, rational folds, gradient staging, the optimizer step, and every persisted model snapshot; they remain counted, audited in `bed_statuses`/`excluded_sample_ids`, and their quarantine registry is checkpointed.
- **Rollback Replay Split/Whole Parity**: After a fenced rollback, replaying one corpus as `replay_group` partitions through `POST /api/v1/beds/commit` must produce the same quantized weights, bias, readout digest, and per-sample predictions as one whole-batch commit (`max_abs_diff == 0`), including regimes with a large hydrogen-partial-pressure offset and a constant (zero-variance fallback) LHSV column.
- **Healthy-Bed Quorum Ruling**: Each commit receipt carries `decision` (`released` or `quorum_hold`), `decision_code` (`QUORUM_MET`, `QUORUM_INSUFFICIENT`, `NO_HEALTHY_BEDS`, or `OPERATOR_OVERRIDE`), and a human-readable `decision_reason`. A batch with fewer than `min_healthy_beds` (default 3) healthy beds is accepted and persisted as an audit generation but does not update the model; scheduling continues on the last quorum-certified weights. `force_release=true` overrides the hold and is recorded as `OPERATOR_OVERRIDE`.

## 3. HTTP Contract

All responses use `application/json; charset=utf-8`.

- `GET /healthz` -> `200 OK` with `{status, service, generation_id, journal_mode}`.
- `GET /routes` -> `200 OK` with registered endpoint catalog.
- `POST /api/v1/beds/commit` -> Request `{batch_key, records, expected_generation?, cutoff_cycle_hour?, min_healthy_beds?, force_release?, replay_group?, replay_group_chunk?, replay_group_chunk_count?, replay_group_final?}`:
  - `200 OK` with committed or idempotently replayed receipt (`replayed: bool`). The receipt includes `decision`, `decision_code`, `decision_reason`, `adjudication`, `model_updated`, `quarantined_beds`, `bed_statuses`, `excluded_sample_ids`, `excluded_bed_keys`, weights/bias/digest, and `replay_group*` fields when used.
  - A non-final `replay_group` chunk returns `200 OK` with `committed: false` and `decision: "replay_group_staging"` without advancing the active generation; the final chunk commits the canonical whole-group reduction.
  - A sub-quorum batch returns `200 OK` with `decision: "quorum_hold"` and unchanged model weights (audit checkpoint advanced).
  - `400 Bad Request` on invalid JSON or schema validation failure.
  - `409 Conflict` on stale `expected_generation` or conflicting `batch_key` payload digest (including duplicate sample IDs across merged folds).
- `GET /api/v1/beds/state` -> `200 OK` with active generation, step index, readout digest, weights, bias, staged count, drift magnitude, quarantined beds, and feature stats.
- `POST /api/v1/beds/rollback` -> Request `{target_generation, expected_generation?}`:
  - `200 OK` with newly fenced generation ID, restored step index, and zeroed staged buffer count.
  - `404 Not Found` on missing or out-of-range target generation.
  - `409 Conflict` on stale `expected_generation`.
- `POST /api/v1/beds/parity` -> Request `{batch_size?, num_shards?, seed?, records?}` -> `200 OK` with six-mode parity verification report.

## 4. CLI Contract

- `python3 -m coaltar_hydro_denitro demo [--db-path PATH] [--seed N]`
- `python3 -m coaltar_hydro_denitro bench [--items N] [--batches M] [--seed N]`
- `python3 -m coaltar_hydro_denitro fault-replay [--seed N]` (also embeds the coking-replay scenario)
- `python3 -m coaltar_hydro_denitro coking-replay [--seed N] [--chunk-size N] [--items N] [--batches M] [--h2-offset-mpa F]`
- `python3 -m coaltar_hydro_denitro serve [--host HOST] [--port PORT] [--db-path PATH]`

## 5. Planned Phase-2 Interfaces

- Campaign-scoped checkpoint queries (`GET /api/v1/campaigns/{campaign_id}/generations`).
- Asynchronous retraction batch webhook (`POST /api/v1/beds/retract`) backed by signed laboratory assay manifests.
- Configurable multi-target feature-weight matrices in `config/defaults.json`.
