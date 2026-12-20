ifeq ($(OS),Windows_NT)
PY ?= .venv/Scripts/python.exe
PYTHON ?= python
else
PY ?= .venv/bin/python
PYTHON ?= python3
endif

TORCH_INDEX_URL ?=
TORCH_CUDA_INDEX_URL ?= https://download.pytorch.org/whl/cu124

.DEFAULT_GOAL := help

.PHONY: help install install-cuda fetch split ood-grid eval gate-negative bench smoke test lint typecheck fixture-integrity check serve docker clean

help:
	@"$(PYTHON)" -c "lines = ['DefectOps Makefile targets:', '  install            Create .venv and install defectops[dev,train,export,serve] (set TORCH_INDEX_URL to override PyTorch wheel index)', '  install-cuda       Create .venv, install CUDA PyTorch from TORCH_CUDA_INDEX_URL, and install defectops[dev,train,export,serve]', '  smoke              Run 1-epoch PyTorch smoke training check (--json)', '  fetch              Download and SHA-256-verify datasets from the manifest', '  split              Build deterministic zero-leakage fixture splits (--json)', '  ood-grid           Render deterministic OOD corruption contact-sheet PNG', '  eval               Run zero-leakage PatchCore evaluation suite and gate check', '  gate-negative      Run mutation-precondition negative controls against the eval gate', '  bench              Run hardware-tagged ONNX FP32/FP16/INT8 Pareto benchmark', '  serve              Start FastAPI ONNX Runtime inference service and workbench UI (--auto-prepare)', '  test               Run pytest with coverage report', '  lint               Run ruff lint checks on src/ and tests/', '  typecheck          Run mypy static type checks', '  fixture-integrity  Run fixture manifest integrity tests', '  check              Run lint, typecheck, test, and fixture-integrity', '  clean              Remove build, cache, and coverage artifacts (keeps .venv)', '  docker             Build multi-stage non-root ONNX CPU container image (defectops:local)']; print('\n'.join(lines))"

install:
	"$(PYTHON)" -c "import sys; assert sys.version_info >= (3, 10), 'Python >= 3.10 is required'"
	"$(PYTHON)" -c "import pathlib, subprocess, venv; py = pathlib.Path('$(PY)'); ok = py.exists() and subprocess.run([str(py), '-c', 'import sys; assert sys.version_info >= (3, 10)'], check=False).returncode == 0; None if ok else venv.create('.venv', with_pip=True, clear=pathlib.Path('.venv').exists())"
	"$(PY)" -m pip install --upgrade pip setuptools
ifneq ($(strip $(TORCH_INDEX_URL)),)
	"$(PY)" -m pip uninstall -y torch torchvision
	"$(PY)" -m pip install torch torchvision --index-url "$(TORCH_INDEX_URL)"
endif
	"$(PY)" -m pip install -e ".[dev,train,export,serve]"

install-cuda:
	"$(PYTHON)" -c "import sys; assert sys.version_info >= (3, 10), 'Python >= 3.10 is required'"
	"$(PYTHON)" -c "import pathlib, subprocess, venv; py = pathlib.Path('$(PY)'); ok = py.exists() and subprocess.run([str(py), '-c', 'import sys; assert sys.version_info >= (3, 10)'], check=False).returncode == 0; None if ok else venv.create('.venv', with_pip=True, clear=pathlib.Path('.venv').exists())"
	"$(PY)" -m pip install --upgrade pip setuptools
	"$(PY)" -m pip uninstall -y torch torchvision
	"$(PY)" -m pip install torch torchvision --index-url "$(TORCH_CUDA_INDEX_URL)"
	"$(PY)" -m pip install -e ".[dev,train,export,serve]"

smoke:
	"$(PY)" -m defectops smoke --json

test:
	"$(PY)" -m pytest --cov --cov-report=term-missing

lint:
	"$(PY)" -m ruff check src tests

typecheck:
	"$(PY)" -m mypy

fixture-integrity:
	"$(PY)" -m pytest tests/test_fixtures.py -k integrity

check: lint typecheck test fixture-integrity

fetch:
	"$(PY)" -m defectops fetch

split:
	"$(PY)" -m defectops split --json

ood-grid:
	"$(PY)" -m defectops ood-grid

eval:
	"$(PY)" -m defectops eval --image-size 32

gate-negative:
	"$(PY)" -m defectops gate-negative

bench:
	"$(PY)" -m defectops bench

serve:
	"$(PY)" -m defectops serve --auto-prepare

docker:
	docker build -t defectops:local .

clean:
	"$(PYTHON)" -c "import pathlib, shutil; root = pathlib.Path('.'); targets = ['.pytest_cache', '.mypy_cache', '.ruff_cache', 'htmlcov', 'build', 'dist', '.coverage', 'coverage.xml']; [shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True) for p in (root / t for t in targets) if p.exists()]; [shutil.rmtree(p, ignore_errors=True) for pattern in ('*.egg-info', 'src/*.egg-info') for p in root.glob(pattern) if p.is_dir()]; [shutil.rmtree(p, ignore_errors=True) for p in root.rglob('__pycache__') if '.venv' not in p.parts]"
