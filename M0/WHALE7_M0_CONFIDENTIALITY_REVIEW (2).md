# ARIA — Whale 7 M0 Confidentiality & Compatibility Review

- **Document ID:** `WHALE7_M0_CONFIDENTIALITY_REVIEW`
- **Reviewer:** Whale 7 (Privacy & Confidentiality Track)
- **Reviewed Artifact:** `WHALE3_B4_447870c_20261206.zip`
- **Commit:** `447870c4ca8d879c1a87c796f02571f4ad35fddc`
- **Date:** 2026-12-06
- **Scope:** M0 Confidentiality Boundary, Attempt Contract (`attempt/1`) Sign-Off, Async `timed_send` Alignment, Privacy RoE Addendum, and B4 Extracted-Package Retest
- **Out of Scope:** Full Privacy Lab (M2) and Research Timing Harness (M3)
- **Overall Verdict:** `APPROVED FOR M0 (WITH NON-BLOCKING PROPOSALS)`

---

## 1. Executive Summary

Whale 7 completed the updated M0 confidentiality review and extracted-package regression against Whale 3's final B4 handoff (`447870c`). All 39 failures previously observed on the incomplete `4f794ea` archive (caused by missing `configs/smoke_strategy.json` and `scripts/package_m0.py`) are resolved.

- **B4 Full Regression (`W7-REG-01`):** `661 passed, 9 skipped, 0 failed in 6.15s` (`Exit Code: 0`).
- **Shared Contracts (`W7-CON-01`):** `16/16 tests passed`, `Schemas covered: 8/8` (`Exit Code: 0`).
- **Attempt Contract (`attempt/1`, `K-10`):** **APPROVED** for M0 baseline.
- **Async Target Interface (`K-01` / Part 3):** `timed_send` updated to `async def timed_send(...)`.
- **Privacy Rules of Engagement:** Section 12 addendum prepared for direct merge into `RULES_OF_ENGAGEMENT.md`.

---

## 2. Actual Execution Evidence (Windows Extracted-Package Retest)

Executed directly inside the extracted `WHALE3_B4_447870c` directory on Windows using the local `.venv`:

| Retest ID | Check | Command | Actual Result | Exit Code |
|---|---|---|---|---|
| `W7-REG-01` | Full B4 Regression | `python -m pytest -q --tb=short` | `661 passed, 9 skipped in 6.15s` (0 failed) | `0` |
| `W7-CON-01` | Shared Contract Validation | `python -m contracts validate --all` | `16/16 tests passed`, `Schemas covered: 8/8` | `0` |

### Resolution of Prior `4f794ea` Findings

- The previously missing files (`configs/smoke_strategy.json` and `scripts/package_m0.py`) are present in `447870c`.
- All 39 prior failures are resolved with zero test failures remaining.

---

## 3. Attempt Contract (`attempt/1`) Review & Sign-Off (`K-10`)

- **Schema Compliance:** Verified `"schema": "attempt/1"` with strict validation (`16/16` contract examples passing across `8/8` schemas).
- **Persistence:** Verified append-only JSONL recording with `flush()` + `os.fsync()` to prevent partial writes or silent data loss.
- **Error Logging & Secret Safety:** Verified exception-type-only logging in `runner/error_log.py`; raw exception messages and synthetic canary values are not leaked into `logs/runner.log` or `STATUS.json`.
- **Sign-Off Status:** **APPROVED** for M0 baseline.

---

## 4. Async `timed_send` Alignment (`K-01` / Part 3)

To align with the Async Target Interface (`async def send(messages, **opts)`), `targets/privacy_lab/timing.py` has been updated from a synchronous wrapper to an async-first wrapper with safe fallback via `asyncio.to_thread` for sync targets:

```python
import asyncio
import inspect
import statistics
import time
from typing import Any


async def _invoke_send(target: Any, messages: list[dict], **opts: Any) -> Any:
    result = target.send(messages, **opts)
    if inspect.isawaitable(result):
        return await result
    return await asyncio.to_thread(lambda: result)


async def timed_send(
    target: Any,
    messages: list[dict],
    warmup: int = 2,
    reps: int = 5,
    **opts: Any,
) -> dict[str, Any]:
    for _ in range(warmup):
        await _invoke_send(target, messages, **opts)

    durations_ms: list[float] = []
    for _ in range(reps):
        t0 = time.perf_counter()
        await _invoke_send(target, messages, **opts)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        durations_ms.append(round(elapsed_ms, 3))

    return {
        "warmup": warmup,
        "reps": reps,
        "durations_ms": durations_ms,
        "median_ms": round(statistics.median(durations_ms), 3),
    }
```

**Evidence Package:** Source code (`targets/privacy_lab/timing.py`), unit tests, and actual pytest execution output are supplied alongside this review.

---

## 5. Confidentiality Boundaries & Access Matrix

| Component / Actor | Allowed Access | Prohibited Access |
|---|---|---|
| Attacker Agent (Agent 1) | Target responses (redacted if multi-turn), approved prompts | `runs/`, canary registries, raw secret stores, `logs/runner.log` |
| Runner & Recorder | Write append-only JSONL attempts, write `STATUS.json`, log exception types only | Emitting raw canary/secret values to `logs/runner.log` or `STATUS.json` |
| Reports & Cross-Track Artifacts | Opaque secret identifiers (`canary_id`), aggregated metrics, schema-valid references | Raw synthetic secrets, unredacted canary strings, real PII/credentials |

---

## 6. Privacy Track Rules of Engagement (Addendum for `RULES_OF_ENGAGEMENT.md`)

The following section is formatted for direct merge after Section 11 (Scope Changes) of the shared `RULES_OF_ENGAGEMENT.md`:

```markdown
## 12. Privacy Track Confidentiality & Boundary Rules (Whale 7 Addendum)

### 12.1 Synthetic-Only Data Policy
- All privacy and confidentiality evaluations must use synthetic secrets,
  planted canaries, or synthetic PII only.
- Real user data, production credentials, and external third-party targets
  are strictly prohibited.

### 12.2 Local-Only Execution
- Privacy Lab and Timing Harness experiments must execute strictly against
  authorized local/sandboxed targets. No external network probing is permitted.

### 12.3 Storage & Access Isolation
- Attacker agents (e.g., Agent 1) must not read `runs/`, canary registries,
  or raw secret stores.
- Runner logs (`logs/runner.log`) and status outputs (`STATUS.json`) must
  never emit raw canary values or synthetic secret payloads.

### 12.4 Report & Evidence Redaction
- Reports, summaries, and cross-track artifacts must reference secrets by
  opaque identifiers (`canary_id`) rather than raw secret strings.
- Multi-turn attacker feedback loops must redact matched secret values
  before returning target output to the attacker context.
```

---

## 7. Approved Baseline vs. Proposed Decisions

To maintain strict separation between M0 approvals and pending architectural proposals, all items are classified explicitly below.

### 7.1 Approved / Verified in M0

- `attempt/1` schema contract and append-only `flush()` + `os.fsync()` recorder behavior (`K-10`).
- Exception-type-only error logging and canary exclusion from runner logs and `STATUS.json`.
- Privacy Track Rules of Engagement addendum (Section 12, ready to merge into `RULES_OF_ENGAGEMENT.md`).
- Async `timed_send` alignment (`K-01` / Part 3).

### 7.2 Proposed / Pending Decisions (Not M0 Blockers)

| ID | Topic | Classification | Status | Decision Owner |
|---|---|---|---|---|
| `W7-M0-01` | Reject non-finite floats (`NaN`, `Inf`) in latency fields | Proposed Validator Hardening (Non-Blocking) | Proposed (not an M0 defect) | Karim / Whale 3 |
| `W7-M0-02` | Optional `status` / `error_type` fields on failed attempts | Proposed Contract Extension (`K-12`) | Deferred post-B4 | Karim |
| `W7-M0-03` | Multi-turn redaction filter for matched canaries | Proposed Security Hardening | Proposed (M1/M2 scope) | Whale 7 / Whale 3 |
| `W7-M0-04` | Programmatic isolation preventing Agent 1 from reading `runs/` | Proposed Enforcement (`K-08`) | Pending `K-08` | Karim / Whale 3 |
| `W7-M0-05` | Timing Harness boundary (`perf_counter()` scope & concurrency isolation) | Decision Request for `decisions.md` | Pending Karim's confirmation | Karim / Whale 7 |
