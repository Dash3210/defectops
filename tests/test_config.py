"""Unit tests for defectops.train.config and CU budget enforcement."""

from __future__ import annotations

import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from defectops.train.config import (
    COLAB_CU_PER_HOUR,
    BudgetExceededError,
    CUBudgetConfig,
    CUBudgetEstimate,
    TrainConfig,
    estimate_cu_budget,
    estimate_from_smoke,
    seed_everything,
)


def test_config_models_are_frozen_and_forbid_extra() -> None:
    budget = CUBudgetConfig()
    with pytest.raises(ValidationError):
        budget.total_cap_cu = 500.0
    with pytest.raises(ValidationError):
        CUBudgetConfig(unknown_field=1.0)  # type: ignore[call-arg]

    cfg = TrainConfig()
    with pytest.raises(ValidationError):
        cfg.epochs = 10
    with pytest.raises(ValidationError):
        TrainConfig(extra_param="nope")  # type: ignore[call-arg]

    est = CUBudgetEstimate(
        hardware="local_cpu",
        estimated_hours=1.0,
        cu_per_hour=0.0,
        estimated_cu=0.0,
        projected_total_cu=0.0,
        remaining_cu=350.0,
        within_budget=True,
    )
    with pytest.raises(ValidationError):
        est.within_budget = False
    with pytest.raises(ValidationError):
        CUBudgetEstimate(
            hardware="local_cpu",
            estimated_hours=1.0,
            cu_per_hour=0.0,
            estimated_cu=0.0,
            projected_total_cu=0.0,
            remaining_cu=350.0,
            within_budget=True,
            extra=1,  # type: ignore[call-arg]
        )


def test_budget_config_and_train_config_validation() -> None:
    with pytest.raises(ValidationError):
        CUBudgetConfig(total_cap_cu=0.0)
    with pytest.raises(ValidationError):
        CUBudgetConfig(total_cap_cu=351.0)
    with pytest.raises(ValidationError):
        CUBudgetConfig(p3_cap_cu=251.0)
    with pytest.raises(ValidationError):
        CUBudgetConfig(p4_cap_cu=101.0)
    with pytest.raises(ValidationError):
        CUBudgetConfig(total_cap_cu=300.0, p3_cap_cu=250.0, p4_cap_cu=100.0)
    with pytest.raises(ValidationError):
        CUBudgetConfig(total_cap_cu=350.0, spent_cu=351.0)

    # Reject booleans on Pydantic numeric fields
    for kwargs in (
        {"total_cap_cu": True},
        {"p3_cap_cu": False},
        {"p4_cap_cu": True},
        {"spent_cu": True},
    ):
        with pytest.raises(ValidationError):
            CUBudgetConfig(**kwargs)

    for kwargs in (
        {"seed": True},
        {"epochs": True},
        {"batch_size": True},
        {"image_size": True},
        {"learning_rate": True},
    ):
        with pytest.raises(ValidationError):
            TrainConfig(**kwargs)  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        TrainConfig(run_name="")
    with pytest.raises(ValidationError):
        TrainConfig(run_name="   ")
    with pytest.raises(ValidationError):
        TrainConfig(seed=-1)
    with pytest.raises(ValidationError):
        TrainConfig(epochs=0)
    with pytest.raises(ValidationError):
        TrainConfig(batch_size=0)
    with pytest.raises(ValidationError):
        TrainConfig(image_size=24)
    with pytest.raises(ValidationError):
        TrainConfig(image_size=130)
    with pytest.raises(ValidationError):
        TrainConfig(learning_rate=0.0)

    valid = TrainConfig(image_size=64, batch_size=2, epochs=2, seed=0)
    assert valid.image_size == 64


def test_budget_exceeded_total_and_phase_caps() -> None:
    assert issubclass(BudgetExceededError, ValueError)
    budget = CUBudgetConfig()

    # Total cap (> 350 CU): colab_a100 @ 11.77 CU/hr * 30 hr = 353.1 CU
    with pytest.raises(BudgetExceededError):
        estimate_cu_budget("colab_a100", estimated_hours=30.0, budget=budget, enforce=True)

    # P3 cap (250 CU): colab_a100 @ 11.77 CU/hr * 22 hr = 258.94 CU (<= 350, > 250)
    with pytest.raises(BudgetExceededError):
        estimate_cu_budget(
            "colab_a100",
            estimated_hours=22.0,
            budget=budget,
            phase_cap_cu=budget.p3_cap_cu,
            enforce=True,
        )

    # P4 cap (100 CU): colab_l4 @ 4.82 CU/hr * 21 hr = 101.22 CU (> 100)
    with pytest.raises(BudgetExceededError):
        estimate_cu_budget(
            "colab_l4",
            estimated_hours=21.0,
            budget=budget,
            phase_cap_cu=budget.p4_cap_cu,
            enforce=True,
        )

    # Prior spent_cu pushes total over 350
    high_spent = CUBudgetConfig(spent_cu=340.0)
    with pytest.raises(BudgetExceededError):
        estimate_cu_budget("colab_l4", estimated_hours=3.0, budget=high_spent, enforce=True)

    # Non-enforcing returns estimate with within_budget=False
    est = estimate_cu_budget(
        "colab_l4",
        estimated_hours=21.0,
        budget=budget,
        phase_cap_cu=budget.p4_cap_cu,
        enforce=False,
    )
    assert est.within_budget is False
    assert est.estimated_cu == pytest.approx(101.22)


def test_local_hardware_costs_zero_cu() -> None:
    assert COLAB_CU_PER_HOUR["local_cpu"] == 0.0
    assert COLAB_CU_PER_HOUR["local_rtx3080"] == 0.0
    full_spent = CUBudgetConfig(spent_cu=350.0)

    for hw in ("local_cpu", "local_rtx3080"):
        est = estimate_cu_budget(hw, estimated_hours=100.0, budget=full_spent, enforce=True)
        assert est.cu_per_hour == 0.0
        assert est.estimated_cu == 0.0
        assert est.projected_total_cu == 350.0
        assert est.remaining_cu == 0.0
        assert est.within_budget is True


def test_estimate_from_smoke_math_and_validation() -> None:
    est = estimate_from_smoke(
        step_time_sec=1.0,
        steps_per_epoch=360,
        epochs=10,
        hardware="colab_l4",
        enforce=True,
    )
    # 3600 sec == 1.0 hour * 4.82 CU/hr == 4.82 CU
    assert est.estimated_hours == pytest.approx(1.0)
    assert est.cu_per_hour == pytest.approx(4.82)
    assert est.estimated_cu == pytest.approx(4.82)
    assert est.projected_total_cu == pytest.approx(4.82)
    assert est.remaining_cu == pytest.approx(345.18)
    assert est.within_budget is True

    with pytest.raises(ValueError):
        estimate_from_smoke(-0.1, 10, 1, "colab_l4")
    with pytest.raises(ValueError):
        estimate_from_smoke(0.1, 0, 1, "colab_l4")
    with pytest.raises(ValueError):
        estimate_from_smoke(0.1, 10, 0, "colab_l4")
    with pytest.raises(ValueError):
        estimate_cu_budget("colab_l4", estimated_hours=-1.0)
    with pytest.raises(ValueError):
        estimate_cu_budget("colab_l4", estimated_hours=1.0, phase_cap_cu=-1.0)


def test_config_import_does_not_load_torch() -> None:
    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    env = dict(os.environ)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{existing_pp}" if existing_pp else src_dir

    code = (
        "import sys; "
        "import defectops.train.config; "
        "assert 'torch' not in sys.modules, 'torch was imported by config!'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr!r}"


def test_seed_everything_determinism() -> None:
    import torch

    seed_everything(42)
    py_a = [random.random() for _ in range(4)]
    np_a = np.random.rand(4)
    th_a = torch.rand(4)

    seed_everything(42)
    py_b = [random.random() for _ in range(4)]
    np_b = np.random.rand(4)
    th_b = torch.rand(4)

    assert py_a == py_b
    assert np.array_equal(np_a, np_b)
    assert torch.equal(th_a, th_b)


def test_micro_cu_rounding_does_not_bypass_budget() -> None:
    full_spent = CUBudgetConfig(spent_cu=350.0)
    micro_hours = 0.01 / 3600.0

    with pytest.raises(BudgetExceededError):
        estimate_cu_budget(
            "colab_a100",
            estimated_hours=micro_hours,
            budget=full_spent,
            enforce=True,
        )

    with pytest.raises(BudgetExceededError):
        estimate_from_smoke(
            step_time_sec=0.01,
            steps_per_epoch=1,
            epochs=1,
            hardware="colab_a100",
            budget=full_spent,
            enforce=True,
        )

    est = estimate_cu_budget(
        "colab_a100",
        estimated_hours=micro_hours,
        budget=full_spent,
        enforce=False,
    )
    assert est.estimated_cu == 0.0
    assert est.within_budget is False


def test_numeric_functions_reject_booleans() -> None:
    with pytest.raises(TypeError):
        estimate_cu_budget("colab_l4", estimated_hours=True)
    with pytest.raises(TypeError):
        estimate_cu_budget("colab_l4", estimated_hours=1.0, phase_cap_cu=True)
    with pytest.raises(TypeError):
        estimate_from_smoke(True, 1, 1, "colab_l4")
    with pytest.raises(TypeError):
        estimate_from_smoke(1.0, True, 1, "colab_l4")
    with pytest.raises(TypeError):
        estimate_from_smoke(1.0, 1, True, "colab_l4")
    with pytest.raises(TypeError):
        seed_everything(True)


def test_train_package_lazy_getattr() -> None:
    import defectops.train as train_pkg

    assert train_pkg.SmokeTrainResult.__name__ == "SmokeTrainResult"
    with pytest.raises(AttributeError):
        _ = train_pkg.nonexistent_symbol
