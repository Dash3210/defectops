"""Pure NumPy + Pydantic evaluation metrics for industrial anomaly detection."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator


def _reject_bool_input(value: Any) -> Any:
    """Reject boolean inputs on numeric Pydantic fields."""
    if isinstance(value, bool | np.bool_):
        raise ValueError("Boolean values are not allowed for numeric fields")
    return value


def _validate_non_bool_float(
    value: float,
    name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    strict_min: bool = False,
) -> float:
    """Validate a finite real number while rejecting booleans."""
    if isinstance(value, bool) or not isinstance(value, int | float | np.integer | np.floating):
        raise ValueError(f"{name} must be a finite real number, got {value!r}")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if min_value is not None:
        if strict_min and val <= min_value:
            raise ValueError(f"{name} must be > {min_value}, got {val!r}")
        if not strict_min and val < min_value:
            raise ValueError(f"{name} must be >= {min_value}, got {val!r}")
    if max_value is not None and val > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {val!r}")
    return val


def _validate_non_bool_int(value: int, name: str, *, min_value: int = 0) -> int:
    """Validate an integer parameter while rejecting booleans."""
    if isinstance(value, bool) or not isinstance(value, int | np.integer):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    val = int(value)
    if val < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {val!r}")
    return val


def _to_1d_binary_labels(labels: Sequence[int] | np.ndarray) -> np.ndarray:
    """Validate and convert 1D binary {0, 1} labels into an int64 array."""
    if isinstance(labels, np.ndarray):
        if labels.ndim != 1 or labels.size == 0:
            raise ValueError(f"labels must be non-empty 1D, got shape {labels.shape}")
        if labels.dtype == np.bool_ or not np.issubdtype(labels.dtype, np.integer):
            raise ValueError(f"labels must have integer dtype {{0, 1}}, got {labels.dtype}")
        arr = labels.astype(np.int64, copy=False)
        if not bool(np.all((arr == 0) | (arr == 1))):
            raise ValueError("labels must contain only 0 and 1")
        return arr

    if isinstance(labels, str | bytes) or not isinstance(labels, Sequence):
        raise ValueError(f"labels must be a 1D sequence or ndarray, got {type(labels).__name__}")
    items = list(labels)
    if not items:
        raise ValueError("labels must be non-empty")
    parsed: list[int] = []
    for item in items:
        if isinstance(item, bool) or not isinstance(item, int | np.integer):
            raise ValueError(f"labels must contain integer 0 or 1 (no bools), got {item!r}")
        val = int(item)
        if val not in (0, 1):
            raise ValueError(f"labels must contain only 0 and 1, got {val!r}")
        parsed.append(val)
    return np.asarray(parsed, dtype=np.int64)


def _to_1d_float_array(
    values: Sequence[float] | np.ndarray,
    name: str,
    *,
    allow_empty: bool = False,
) -> np.ndarray:
    """Validate and convert 1D finite real values into a float64 array."""
    if isinstance(values, np.ndarray):
        if values.ndim != 1:
            raise ValueError(f"{name} must be 1D, got shape {values.shape}")
        if not allow_empty and values.size == 0:
            raise ValueError(f"{name} must be non-empty")
        if values.dtype == np.bool_ or not (
            np.issubdtype(values.dtype, np.floating) or np.issubdtype(values.dtype, np.integer)
        ):
            raise ValueError(f"{name} must have numeric dtype, got {values.dtype}")
        arr = values.astype(np.float64, copy=False)
    else:
        if isinstance(values, str | bytes) or not isinstance(values, Sequence):
            msg = f"{name} must be a 1D sequence or ndarray, got {type(values).__name__}"
            raise ValueError(msg)
        items = list(values)
        if not allow_empty and not items:
            raise ValueError(f"{name} must be non-empty")
        parsed: list[float] = []
        for item in items:
            if isinstance(item, bool) or not isinstance(
                item, int | float | np.integer | np.floating
            ):
                raise ValueError(f"{name} must contain real numbers (no bools), got {item!r}")
            parsed.append(float(item))
        arr = np.asarray(parsed, dtype=np.float64)

    if not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def _validate_labels_and_scores(
    labels: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    *,
    require_both_classes: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate paired 1D binary labels and finite score arrays."""
    y = _to_1d_binary_labels(labels)
    s = _to_1d_float_array(scores, "scores")
    if y.size != s.size:
        raise ValueError(f"labels ({y.size}) and scores ({s.size}) must have equal length")
    if require_both_classes:
        n_pos = int(np.sum(y == 1))
        n_neg = int(y.size - n_pos)
        if n_pos == 0 or n_neg == 0:
            raise ValueError("Both positive (1) and negative (0) classes must be present")
    return y, s


def _label_4_connected(fg_mask: np.ndarray, start_id: int) -> tuple[np.ndarray, int]:
    """Label 4-connected foreground components in a 2D boolean mask."""
    comp_map = np.zeros(fg_mask.shape, dtype=np.int64)
    h, w = fg_mask.shape
    comp_id = start_id
    for start_r, start_c in np.argwhere(fg_mask):
        sr = int(start_r)
        sc = int(start_c)
        if comp_map[sr, sc] != 0:
            continue
        comp_id += 1
        comp_map[sr, sc] = comp_id
        queue: deque[tuple[int, int]] = deque([(sr, sc)])
        while queue:
            r, c = queue.popleft()
            if r > 0 and fg_mask[r - 1, c] and comp_map[r - 1, c] == 0:
                comp_map[r - 1, c] = comp_id
                queue.append((r - 1, c))
            if r + 1 < h and fg_mask[r + 1, c] and comp_map[r + 1, c] == 0:
                comp_map[r + 1, c] = comp_id
                queue.append((r + 1, c))
            if c > 0 and fg_mask[r, c - 1] and comp_map[r, c - 1] == 0:
                comp_map[r, c - 1] = comp_id
                queue.append((r, c - 1))
            if c + 1 < w and fg_mask[r, c + 1] and comp_map[r, c + 1] == 0:
                comp_map[r, c + 1] = comp_id
                queue.append((r, c + 1))
    return comp_map, comp_id


class EvaluationMetrics(BaseModel):
    """Immutable evaluation metric summary for image and pixel anomaly detection."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    image_auroc: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    pixel_aupro: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    defect_f1: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    recall_at_5pct_fpr: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    ece: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    fpr_at_threshold: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    threshold: float = Field(allow_inf_nan=False)
    num_samples: int = Field(ge=1)
    num_defects: int = Field(ge=0)

    @field_validator(
        "image_auroc",
        "pixel_aupro",
        "defect_f1",
        "recall_at_5pct_fpr",
        "ece",
        "fpr_at_threshold",
        "threshold",
        "num_samples",
        "num_defects",
        mode="before",
    )
    @classmethod
    def _reject_bools(cls, value: Any) -> Any:
        return _reject_bool_input(value)


def compute_image_auroc(
    labels: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
) -> float:
    """Compute exact tie-aware image-level AUROC via Mann-Whitney U rank-sum."""
    y, s = _validate_labels_and_scores(labels, scores, require_both_classes=True)
    n_pos = int(np.sum(y == 1))
    n_neg = int(y.size - n_pos)

    order = np.argsort(s, kind="mergesort")
    sorted_s = s[order]
    sorted_y = y[order]

    ranks = np.empty(s.size, dtype=np.float64)
    idx = 0
    n = s.size
    while idx < n:
        end = idx + 1
        while end < n and sorted_s[end] == sorted_s[idx]:
            end += 1
        # Average 1-based rank across tied group [idx, end)
        avg_rank = 0.5 * ((idx + 1) + end)
        ranks[idx:end] = avg_rank
        idx = end

    rank_sum_pos = float(np.sum(ranks[sorted_y == 1]))
    u_stat = rank_sum_pos - 0.5 * n_pos * (n_pos + 1)
    auroc = u_stat / float(n_pos * n_neg)
    return float(np.clip(auroc, 0.0, 1.0))


def compute_pixel_aupro(
    masks: Sequence[np.ndarray],
    anomaly_maps: Sequence[np.ndarray],
    *,
    max_fpr: float = 0.30,
    num_thresholds: int = 200,
) -> float:
    """Compute normalized pixel-level Area Under the PRO curve up to `max_fpr`."""
    fpr_limit = _validate_non_bool_float(
        max_fpr, "max_fpr", min_value=0.0, max_value=1.0, strict_min=True
    )
    n_thresh = _validate_non_bool_int(num_thresholds, "num_thresholds", min_value=2)

    if isinstance(masks, str | bytes) or not isinstance(masks, Sequence):
        raise ValueError("masks must be a non-empty sequence of 2D arrays")
    if isinstance(anomaly_maps, str | bytes) or not isinstance(anomaly_maps, Sequence):
        raise ValueError("anomaly_maps must be a non-empty sequence of 2D arrays")
    if len(masks) == 0 or len(masks) != len(anomaly_maps):
        raise ValueError("masks and anomaly_maps must be non-empty sequences of equal length")

    comp_maps: list[np.ndarray] = []
    flat_scores: list[np.ndarray] = []
    next_comp_id = 0

    for idx, (mask, amap) in enumerate(zip(masks, anomaly_maps, strict=True)):
        if not isinstance(mask, np.ndarray) or mask.ndim != 2:
            raise ValueError(f"masks[{idx}] must be a 2D numpy.ndarray")
        if mask.shape[0] <= 0 or mask.shape[1] <= 0:
            raise ValueError(f"masks[{idx}] must have non-zero shape, got {mask.shape}")
        if mask.dtype == np.bool_ or not np.issubdtype(mask.dtype, np.integer):
            raise ValueError(f"masks[{idx}] must have integer dtype, got {mask.dtype}")
        is_binary_01 = bool(np.all((mask == 0) | (mask == 1)))
        is_binary_255 = bool(np.all((mask == 0) | (mask == 255)))
        if not (is_binary_01 or is_binary_255):
            raise ValueError(f"masks[{idx}] must contain strictly {{0, 1}} or {{0, 255}}")

        if not isinstance(amap, np.ndarray) or amap.ndim != 2 or amap.shape != mask.shape:
            raise ValueError(f"anomaly_maps[{idx}] must match mask shape {mask.shape}")
        if amap.dtype == np.bool_ or not (
            np.issubdtype(amap.dtype, np.floating) or np.issubdtype(amap.dtype, np.integer)
        ):
            raise ValueError(f"anomaly_maps[{idx}] must have numeric dtype, got {amap.dtype}")
        amap_f = amap.astype(np.float64, copy=False)
        if not bool(np.all(np.isfinite(amap_f))):
            raise ValueError(f"anomaly_maps[{idx}] must contain only finite values")

        comp_map, next_comp_id = _label_4_connected(mask > 0, next_comp_id)
        comp_maps.append(comp_map.ravel())
        flat_scores.append(amap_f.ravel())

    num_components = next_comp_id
    if num_components == 0:
        raise ValueError("masks must contain at least one foreground defect component")

    all_comp_ids = np.concatenate(comp_maps)
    all_scores = np.concatenate(flat_scores)
    bg_mask = all_comp_ids == 0
    total_bg = int(np.sum(bg_mask))
    if total_bg == 0:
        raise ValueError("masks must contain at least one background pixel")

    bg_scores_sorted = np.sort(all_scores[bg_mask])
    fg_mask = ~bg_mask
    fg_scores = all_scores[fg_mask]
    fg_comps = all_comp_ids[fg_mask] - 1
    comp_areas = np.bincount(fg_comps, minlength=num_components).astype(np.float64)

    fg_order = np.argsort(fg_scores, kind="mergesort")
    s_fg = fg_scores[fg_order]
    c_fg = fg_comps[fg_order]

    min_s = float(all_scores.min())
    max_s = float(all_scores.max())
    thresh_parts = [
        np.linspace(min_s, max_s, n_thresh, dtype=np.float64),
        np.quantile(all_scores, np.linspace(0.0, 1.0, n_thresh)),
        np.quantile(bg_scores_sorted, np.linspace(max(0.0, 1.0 - fpr_limit), 1.0, n_thresh)),
        np.array([np.inf], dtype=np.float64),
    ]
    if all_scores.size <= 4096:
        thresh_parts.append(np.unique(all_scores))
    thresholds = np.unique(np.concatenate(thresh_parts))[::-1]

    overlaps = np.zeros(num_components, dtype=np.float64)
    idx_old = s_fg.size
    fpr_vals: list[float] = []
    pro_vals: list[float] = []

    for thresh in thresholds:
        if np.isposinf(thresh):
            idx_new = s_fg.size
            fp_bg = 0
        else:
            idx_new = int(np.searchsorted(s_fg, thresh, side="left"))
            fp_bg = total_bg - int(np.searchsorted(bg_scores_sorted, thresh, side="left"))
        if idx_new < idx_old:
            overlaps += np.bincount(c_fg[idx_new:idx_old], minlength=num_components)
            idx_old = idx_new
        fpr_vals.append(fp_bg / float(total_bg))
        pro_vals.append(float(np.mean(overlaps / comp_areas)))

    fpr_arr = np.asarray(fpr_vals, dtype=np.float64)
    pro_arr = np.asarray(pro_vals, dtype=np.float64)
    sort_idx = np.lexsort((pro_arr, fpr_arr))
    fpr_arr = fpr_arr[sort_idx]
    pro_arr = pro_arr[sort_idx]

    le_mask = fpr_arr <= fpr_limit
    fpr_c = fpr_arr[le_mask]
    pro_c = pro_arr[le_mask]
    if fpr_c[-1] < fpr_limit:
        hi_idx = int(np.argmax(fpr_arr > fpr_limit))
        lo_fpr = float(fpr_c[-1])
        lo_pro = float(pro_c[-1])
        hi_fpr = float(fpr_arr[hi_idx])
        hi_pro = float(pro_arr[hi_idx])
        alpha = (fpr_limit - lo_fpr) / (hi_fpr - lo_fpr)
        interp_pro = lo_pro + alpha * (hi_pro - lo_pro)
        fpr_c = np.append(fpr_c, fpr_limit)
        pro_c = np.append(pro_c, interp_pro)

    area = float(np.sum(0.5 * (pro_c[1:] + pro_c[:-1]) * (fpr_c[1:] - fpr_c[:-1])))
    return float(np.clip(area / fpr_limit, 0.0, 1.0))


def compute_defect_f1(
    labels: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    threshold: float,
) -> float:
    """Compute binary F1 score where predicted positive is `scores >= threshold`."""
    y, s = _validate_labels_and_scores(labels, scores)
    thresh = _validate_non_bool_float(threshold, "threshold")
    preds = s >= thresh
    positives = y == 1
    tp = int(np.sum(preds & positives))
    fp = int(np.sum(preds & ~positives))
    fn = int(np.sum(~preds & positives))
    denom = 2 * tp + fp + fn
    return 0.0 if denom == 0 else float((2.0 * tp) / float(denom))


def compute_recall_at_fpr(
    labels: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    *,
    max_fpr: float = 0.05,
) -> tuple[float, float]:
    """Find `(best_recall, chosen_threshold)` with highest recall under `FPR <= max_fpr`."""
    y, s = _validate_labels_and_scores(labels, scores, require_both_classes=True)
    fpr_limit = _validate_non_bool_float(max_fpr, "max_fpr", min_value=0.0, max_value=1.0)

    n_pos = int(np.sum(y == 1))
    n_neg = int(y.size - n_pos)
    unique_scores = np.unique(s)
    max_score = float(unique_scores[-1])
    next_val = math.nextafter(max_score, math.inf)
    sentinel = next_val if math.isfinite(next_val) else math.inf
    candidates = np.append(unique_scores, sentinel)

    best_key: tuple[float, float, float] | None = None
    best_result = (0.0, sentinel)
    pos_mask = y == 1
    neg_mask = ~pos_mask

    for thresh in candidates:
        t = float(thresh)
        preds = s >= t
        fpr = float(np.sum(preds & neg_mask)) / float(n_neg)
        if fpr <= fpr_limit:
            recall = float(np.sum(preds & pos_mask)) / float(n_pos)
            key = (recall, -fpr, t)
            if best_key is None or key > best_key:
                best_key = key
                best_result = (recall, t)

    return best_result


def compute_ece(
    labels: Sequence[int] | np.ndarray,
    probs: Sequence[float] | np.ndarray,
    *,
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error over `n_bins` equal-width bins in `[0.0, 1.0]`."""
    y, p = _validate_labels_and_scores(labels, probs)
    bins = _validate_non_bool_int(n_bins, "n_bins", min_value=1)
    if bool(np.any(p < 0.0)) or bool(np.any(p > 1.0)):
        raise ValueError("probs must lie within [0.0, 1.0]")

    n = float(y.size)
    ece = 0.0
    for b in range(bins):
        lo = b / float(bins)
        hi = (b + 1) / float(bins)
        in_bin = (p >= lo) & (p <= hi) if b == bins - 1 else (p >= lo) & (p < hi)
        count = int(np.sum(in_bin))
        if count > 0:
            acc = float(np.mean(y[in_bin]))
            conf = float(np.mean(p[in_bin]))
            ece += (count / n) * abs(acc - conf)
    return float(np.clip(ece, 0.0, 1.0))


def evaluate_predictions(
    labels: Sequence[int] | np.ndarray,
    raw_scores: Sequence[float] | np.ndarray,
    calibrated_probs: Sequence[float] | np.ndarray,
    masks: Sequence[np.ndarray],
    anomaly_maps: Sequence[np.ndarray],
    *,
    threshold: float,
    max_fpr: float = 0.05,
    pro_max_fpr: float = 0.30,
) -> EvaluationMetrics:
    """Compute full image, pixel, operating-point, and calibration metrics."""
    y = _to_1d_binary_labels(labels)
    raw = _to_1d_float_array(raw_scores, "raw_scores")
    cal = _to_1d_float_array(calibrated_probs, "calibrated_probs")
    thresh = _validate_non_bool_float(threshold, "threshold")

    if not (y.size == raw.size == cal.size == len(masks) == len(anomaly_maps)):
        raise ValueError("labels, raw_scores, calibrated_probs, masks, and anomaly_maps must align")

    image_auroc = compute_image_auroc(y, raw)
    pixel_aupro = compute_pixel_aupro(masks, anomaly_maps, max_fpr=pro_max_fpr)
    defect_f1 = compute_defect_f1(y, cal, thresh)
    recall_at_5pct_fpr, _ = compute_recall_at_fpr(y, raw, max_fpr=max_fpr)
    ece = compute_ece(y, cal)

    neg_mask = y == 0
    fpr_at_threshold = float(np.mean(cal[neg_mask] >= thresh))

    return EvaluationMetrics(
        image_auroc=image_auroc,
        pixel_aupro=pixel_aupro,
        defect_f1=defect_f1,
        recall_at_5pct_fpr=recall_at_5pct_fpr,
        ece=ece,
        fpr_at_threshold=fpr_at_threshold,
        threshold=thresh,
        num_samples=int(y.size),
        num_defects=int(np.sum(y == 1)),
    )
