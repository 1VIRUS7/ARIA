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