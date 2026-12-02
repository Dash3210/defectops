# Architecture Decision Records (ADRs)

This document records the foundational engineering decisions for `defectops`.

---

## ADR-001: Keep PyTorch in the `[train]` Optional Extra

- **Status:** Accepted
- **Decision Method:** Contrastive Language Model (`clm_decide`) chose Option B (`confidence=0.9666`, `P(B)=0.9833` vs `P(A)=0.0167`).

### Context

`defectops` spans lightweight workflows (configuration validation, procedural fixture verification, metadata inspection, and future ONNX Runtime serving) alongside GPU/CPU model training. Bundling `torch` and `torchvision` in core `[project.dependencies]` would force multi-gigabyte framework installs and CUDA/CPU wheel conflicts in environments that never train models.

### Decision

Keep core `[project.dependencies]` minimal (`numpy`, `pillow`, `pydantic`). Declare `torch` and `torchvision` exclusively under `[project.optional-dependencies].train`. Non-training modules (including `defectops.train.config` and CLI commands outside `smoke`/`train`) must not import `torch` at module import time; training entry points lazy-import `torch`.

### Consequences

- Base installs and future `[serve]` / `[export]` environments remain lightweight and fast.
- Developers and CI training runs install `pip install -e ".[dev,train]"` (or `make install` / `make install-cuda`).
- Importing `defectops.train.config` is tested to guarantee `torch` is not loaded into `sys.modules`.

---

## ADR-002: Procedural Fixture Engine with Canonical Raw-Array SHA-256 Manifest

- **Status:** Accepted
- **Decision Method:** Contrastive Language Model (`clm_decide`) chose Option B (`confidence=0.9914`, `P(B)=0.9957` vs `P(A)=0.0043`).

### Context

End-to-end verification of anomaly detection pipelines requires deterministic normal and defective samples with pixel-accurate masks across categories (`pcb_micro`, `metal_nut`, `tile_surface`) and splits (`train`, `cal`, `val`, `test`). Committing raw binary PNG files to git bloats repository history and introduces cross-platform PNG encoder/metadata hash drift.

### Decision

Generate fixtures procedurally via `defectops.data.fixtures` using isolated per-sample `PCG64` generators seeded from SHA-256 digests of `(seed, category, split, index, label)`. Track only `tests/fixtures/manifest.json` in git, storing canonical raw-array SHA-256 digests (`shape:dtype:` + contiguous raw bytes) for every image and mask.

### Consequences

- Zero binary image blobs are committed to git; `tests/fixtures/manifest.json` stays compact and diff-friendly.
- `verify_fixture_manifest` validates bit-exact procedural regeneration hashes across platforms and also validates on-disk PNG round-trips when images are materialized locally.
- Tampering with either the manifest or materialized PNGs is detected immediately via `make fixture-integrity`.

---

## ADR-003: Pydantic v2 Frozen `BaseModel` Configs & Hard Colab Compute-Unit Caps

- **Status:** Accepted
- **Decision Method:** Contrastive Language Model (`clm_decide`) chose Option A (`confidence=0.9775`, `P(A)=0.9887` vs `P(B)=0.0113`).

### Context

Training experiments must be reproducible, strictly validated at configuration boundaries, and protected against accidental cloud GPU overspend on Google Colab.

### Decision

Define training, hardware, and budget schemas as immutable Pydantic v2 `BaseModel` classes (`frozen=True`, `extra="forbid"`). Enforce hard Colab Compute Unit (CU) caps in code before execution:

- **Total project cap:** `<= 350` CU
- **Phase P3 (training) cap:** `<= 250` CU
- **Phase P4 (export/benchmark) cap:** `<= 100` CU
- **Local hardware (`local_cpu`, `local_rtx3080`):** always `0.0` CU

### Consequences

- Configuration typos and post-construction mutations fail fast with `ValidationError`.
- Exceeding total or phase CU caps raises `BudgetExceededError` before compute is consumed.
- Smoke runs project 10-epoch Colab L4 CU usage directly from measured step latency.

---

## ADR-004: POSIX-First Cross-Platform `Makefile`

- **Status:** Accepted

### Context

Development runs on Windows 11 (GNU Make 4.4.1 with `cmd.exe` or POSIX shells) while CI and container workflows run on Linux (`/bin/sh`). Platform-specific shell idioms (such as unquoted Windows paths, backslashes, or `cmd.exe`-only builtins) break portability.

### Decision

Author a single POSIX-first `Makefile` that switches only interpreter defaults via `ifeq ($(OS),Windows_NT)` (`PY ?= .venv/Scripts/python.exe`, `PYTHON ?= python` on Windows; `PY ?= .venv/bin/python`, `PYTHON ?= python3` on POSIX), always uses forward-slash paths, always double-quotes `"$(PY)"` and `"$(PYTHON)"`, and delegates portable bootstrap/cleanup logic to inline Python commands.

### Consequences

- The same `make install`, `make smoke`, and `make check` commands work identically across Windows and Linux without maintaining duplicate script suites.

---

## ADR-005: Pre-Commit Review Scope

- **Status:** Accepted

### Context

Automated multi-step implementation runs can leave partial artifacts or unverified edits if git history is mutated prematurely.

### Decision

Keep pre-commit verification and code review scoped to the local working tree. Do not create git commits or push to remotes during automated build/verification loops; commit and push only after all quality gates (`make check`, `make smoke`) pass and explicit approval is given.

### Consequences

- Working tree diffs remain clean and reviewable prior to commit.
- Unverified code or generated caches never enter git history.
