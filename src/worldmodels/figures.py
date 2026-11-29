from __future__ import annotations

import csv
import hashlib
import importlib
import io
import json
import math
import platform
import shutil
import tempfile
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from .cache import load_cache_manifest
from .checkpoint import load_checkpoint
from .config import DataConfig, ModelConfig, set_seed
from .data import ShardedLatentDataset
from .model import JumpPredictor
from .release import RELEASE_EVIDENCE_STATUSES
from .uncertainty import fit_manifold_index_from_cache

FIGURE_SCHEMA_VERSION = 1
FIGURE_METHODS = ("pca", "tsne", "heatmap")
_LATENT_KEYS = ("z_t", "target", "prediction")
_NUMERIC_SAMPLE_KEYS = (
    "uncertainty",
    "aleatoric",
    "epistemic",
    "manifold_drift",
    "error",
    "cosine",
    "horizon",
)
_STRING_SAMPLE_KEYS = ("regime", "cluster_id", "trajectory_id")
_SVG_NAMESPACE = "http://www.w3.org/2000/svg"
ET.register_namespace("", _SVG_NAMESPACE)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _path_identity(path: str | Path) -> str:
    root = Path(path).resolve()
    if root.is_file():
        return _sha256_file(root)
    if not root.is_dir():
        raise ValueError(f"artifact path does not exist: {root}")
    digest = hashlib.sha256()
    for item in sorted(
        root.rglob("*"), key=lambda value: value.relative_to(root).as_posix()
    ):
        if not item.is_file():
            continue
        digest.update(item.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(_sha256_file(item).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON number is not allowed: {value}")


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"duplicate JSON object key is not allowed: {key}")
        value[key] = item
    return value


def _metadata_from_array(value: np.ndarray) -> dict[str, Any]:
    if value.size != 1 or value.dtype.kind not in "US":
        raise ValueError("metadata_json must be a scalar Unicode string")
    text = value.reshape(()).item()
    if isinstance(text, bytes):
        text = text.decode("utf-8")
    try:
        metadata = json.loads(
            text,
            parse_constant=_reject_json_constant,
            object_pairs_hook=_unique_json_object,
        )
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"metadata_json is invalid: {exc}") from exc
    if not isinstance(metadata, dict):
        raise TypeError("metadata_json must contain an object")
    return metadata


def _normalize_string_array(value: np.ndarray, name: str, count: int) -> np.ndarray:
    if value.ndim != 1 or len(value) != count:
        raise ValueError(f"{name} must have shape [{count}]")
    if value.dtype.kind not in "US":
        raise TypeError(f"{name} must contain strings, not {value.dtype}")
    if value.dtype.kind == "S":
        try:
            value = np.char.decode(value, "utf-8")
        except UnicodeError as exc:
            raise ValueError(f"{name} contains invalid UTF-8") from exc
    return np.asarray(value, dtype=str)


def _validate_arrays(arrays: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    allowed = set(_LATENT_KEYS) | set(_NUMERIC_SAMPLE_KEYS) | set(_STRING_SAMPLE_KEYS)
    allowed.add("sample_index")
    unknown = sorted(set(arrays) - allowed)
    if unknown:
        raise ValueError(f"unsupported figure arrays: {', '.join(unknown)}")
    normalized: dict[str, np.ndarray] = {}
    for name in ("z_t", "target"):
        if name not in arrays:
            raise ValueError(f"required figure array is missing: {name}")
    latent_shape: tuple[int, ...] | None = None
    sample_count: int | None = None
    for name in _LATENT_KEYS:
        if name not in arrays:
            continue
        value = np.asarray(arrays[name])
        if value.dtype.kind not in "fiu" or value.dtype.kind == "b":
            raise TypeError(f"{name} must contain real numeric values")
        if value.ndim not in (2, 3):
            raise ValueError(
                f"{name} must have shape [samples, dim] or [samples, tokens, dim]"
            )
        if value.ndim == 3 and value.shape[1] < 1:
            raise ValueError(f"{name} must contain at least one latent token")
        if value.shape[0] < 2:
            raise ValueError(f"{name} must contain at least two samples")
        if value.shape[-1] < 2:
            raise ValueError(f"{name} must contain at least two latent dimensions")
        if not np.isfinite(value).all():
            raise ValueError(f"{name} contains non-finite values")
        current_shape = value.shape[1:]
        if latent_shape is None:
            latent_shape = current_shape
            sample_count = value.shape[0]
        elif current_shape != latent_shape or value.shape[0] != sample_count:
            raise ValueError(
                "all latent arrays must have matching sample, token, and dimension shapes"
            )
        normalized[name] = value
    if sample_count is None or latent_shape is None:
        raise ValueError("latent arrays are missing")
    for name in _NUMERIC_SAMPLE_KEYS:
        if name not in arrays:
            continue
        value = np.asarray(arrays[name])
        if value.dtype.kind not in "fiu" or value.dtype.kind == "b":
            raise TypeError(f"{name} must contain real numeric values")
        if value.ndim != 1 or len(value) != sample_count:
            raise ValueError(f"{name} must have shape [{sample_count}]")
        if not np.isfinite(value).all():
            raise ValueError(f"{name} contains non-finite values")
        if name in (
            "uncertainty",
            "aleatoric",
            "epistemic",
            "manifold_drift",
            "error",
        ) and np.any(value < 0):
            raise ValueError(f"{name} must contain nonnegative values")
        if name == "cosine" and (np.any(value < -1.000001) or np.any(value > 1.000001)):
            raise ValueError("cosine values must lie in [-1, 1]")
        if name == "horizon" and (
            np.any(value <= 0) or np.any(value != np.floor(value))
        ):
            raise ValueError("horizon must contain positive integers")
        normalized[name] = value
    if "sample_index" in arrays:
        value = np.asarray(arrays["sample_index"])
        if (
            value.dtype.kind not in "iu"
            or value.ndim != 1
            or len(value) != sample_count
        ):
            raise ValueError(
                f"sample_index must be an integer array with shape [{sample_count}]"
            )
        if np.any(value < 0) or len(np.unique(value)) != sample_count:
            raise ValueError("sample_index must contain unique nonnegative integers")
        if value.dtype.kind == "u" and np.any(value > np.iinfo(np.int64).max):
            raise ValueError("sample_index values must fit in signed 64-bit integers")
        normalized["sample_index"] = value.astype(np.int64, copy=False)
    for name in _STRING_SAMPLE_KEYS:
        if name in arrays:
            normalized[name] = _normalize_string_array(
                np.asarray(arrays[name]), name, sample_count
            )
    return normalized


def load_figure_data(
    path: str | Path,
) -> tuple[dict[str, np.ndarray], dict[str, Any], str]:
    source_path = Path(path).resolve()
    if not source_path.is_file():
        raise ValueError(f"figure input does not exist: {source_path}")
    data = source_path.read_bytes()
    try:
        archive = np.load(io.BytesIO(data), allow_pickle=False)
    except (OSError, ValueError) as exc:
        raise ValueError(f"cannot read figure NPZ input {source_path}: {exc}") from exc
    if not isinstance(archive, np.lib.npyio.NpzFile):
        raise TypeError("figure input must be an NPZ archive")
    with archive:
        if len(set(archive.files)) != len(archive.files):
            raise ValueError("figure NPZ input contains duplicate array names")
        raw = {name: archive[name] for name in archive.files}
    metadata = (
        _metadata_from_array(raw.pop("metadata_json")) if "metadata_json" in raw else {}
    )
    arrays = _validate_arrays(raw)
    return arrays, metadata, hashlib.sha256(data).hexdigest()


def _npz_bytes(arrays: Mapping[str, np.ndarray], metadata: Mapping[str, Any]) -> bytes:
    buffer = io.BytesIO()
    payload: dict[str, np.ndarray] = {
        name: np.asarray(value) for name, value in arrays.items()
    }
    payload["metadata_json"] = np.asarray(
        json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False)
    )
    np.savez_compressed(buffer, **payload)
    return buffer.getvalue()


def _csv_bytes(fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {
                key: (" | ".join(value) if isinstance(value, list) else value)
                for key, value in row.items()
            }
        )
    return buffer.getvalue().encode("utf-8")


def _json_bytes(value: object) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode(
        "utf-8"
    )


def _sample_indices(count: int, max_points: int, seed: int) -> np.ndarray:
    if count <= max_points:
        return np.arange(count, dtype=np.int64)
    generator = np.random.default_rng(seed)
    return np.sort(generator.choice(count, size=max_points, replace=False)).astype(
        np.int64
    )


def _flatten_latents(value: np.ndarray) -> np.ndarray:
    return value.reshape(value.shape[0], -1).astype(np.float64, copy=False)


def _pca_coordinates(
    matrices: Mapping[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    names = list(matrices)
    combined = np.concatenate([matrices[name] for name in names], axis=0)
    mean = combined.mean(axis=0)
    centered = combined - mean
    _, singular_values, right = np.linalg.svd(centered, full_matrices=False)
    components = right[:2].copy()
    if components.shape[0] < 2:
        components = np.vstack((components, np.zeros((1, combined.shape[1]))))
    for component_index in range(2):
        pivot = int(np.argmax(np.abs(components[component_index])))
        if components[component_index, pivot] < 0:
            components[component_index] *= -1
    coordinates = {
        name: (matrix - mean) @ components.T for name, matrix in matrices.items()
    }
    variance = singular_values**2
    total = float(variance.sum())
    explained = (
        [float(value / total) for value in variance[:2]] if total > 0 else [0.0, 0.0]
    )
    explained.extend([0.0] * (2 - len(explained)))
    return coordinates, {
        "explained_variance_ratio": explained,
        "centered": True,
        "sign_normalized": True,
        "fit_groups": names,
        "rank": int(np.linalg.matrix_rank(centered)),
    }


def _tsne_coordinates(
    matrices: Mapping[str, np.ndarray],
    pca: Mapping[str, np.ndarray],
    *,
    seed: int,
    perplexity: float,
) -> tuple[dict[str, np.ndarray] | None, dict[str, Any]]:
    names = list(matrices)
    combined = np.concatenate([matrices[name] for name in names], axis=0)
    sample_count = combined.shape[0]
    if sample_count < 4:
        return None, {
            "status": "insufficient_samples",
            "sample_count": sample_count,
            "detail": "t-SNE requires at least four combined samples",
        }
    try:
        module = importlib.import_module("sklearn.manifold")
    except ImportError:
        return None, {
            "status": "unavailable_dependency",
            "detail": "scikit-learn is not installed; t-SNE was not generated",
        }
    estimator = module.TSNE(
        n_components=2,
        perplexity=perplexity,
        init=np.concatenate([pca[name] for name in names], axis=0),
        learning_rate="auto",
        random_state=seed,
    )
    embedding = np.asarray(estimator.fit_transform(combined), dtype=np.float64)
    if embedding.shape != (sample_count, 2) or not np.isfinite(embedding).all():
        raise ValueError("t-SNE returned an invalid embedding")
    coordinates: dict[str, np.ndarray] = {}
    offset = 0
    for name in names:
        count = matrices[name].shape[0]
        coordinates[name] = embedding[offset : offset + count]
        offset += count
    try:
        version = importlib.import_module("sklearn").__version__
    except (ImportError, AttributeError):
        version = "unknown"
    return coordinates, {
        "status": "generated",
        "scikit_learn_version": version,
        "perplexity": float(perplexity),
        "requested_perplexity": float(perplexity),
        "init": "shared_pca",
        "random_state": seed,
        "fit_groups": names,
    }


def _color_value(arrays: Mapping[str, np.ndarray], index: int) -> float | None:
    for name in ("horizon", "uncertainty"):
        if name in arrays:
            return float(arrays[name][index])
    return None


def _point_label(arrays: Mapping[str, np.ndarray], index: int) -> str:
    for name in ("regime", "cluster_id", "trajectory_id"):
        if name in arrays:
            return str(arrays[name][index])
    return ""


def _color_by(arrays: Mapping[str, np.ndarray]) -> str:
    for name in ("horizon", "uncertainty"):
        if name in arrays:
            return name
    return "none"


def _mix_color(value: float) -> str:
    value = min(1.0, max(0.0, value))
    start = np.asarray((31, 78, 121), dtype=np.float64)
    end = np.asarray((230, 126, 34), dtype=np.float64)
    rgb = np.rint(start + (end - start) * value).astype(int)
    return "#" + "".join(f"{channel:02x}" for channel in rgb)


def _svg_parent(parent: ET.Element, tag: str, **attributes: object) -> ET.Element:
    return ET.SubElement(parent, f"{{{_SVG_NAMESPACE}}}{tag}", attributes)


def _svg_text(
    parent: ET.Element,
    x: float,
    y: float,
    text: object,
    *,
    size: int = 12,
    anchor: str = "start",
    fill: str = "#263238",
) -> ET.Element:
    element = _svg_parent(
        parent,
        "text",
        x=f"{x:.2f}",
        y=f"{y:.2f}",
        **{
            "font-family": "DejaVu Sans, Arial, sans-serif",
            "font-size": str(size),
            "text-anchor": anchor,
            "fill": fill,
        },
    )
    element.text = str(text)
    return element


def _number(value: float) -> str:
    return f"{value:.4g}"


def _shared_bounds(
    coordinates: Mapping[str, np.ndarray],
) -> tuple[float, float, float, float]:
    combined = np.concatenate(list(coordinates.values()), axis=0)
    x_min, y_min = combined.min(axis=0)
    x_max, y_max = combined.max(axis=0)
    x_span = max(float(x_max - x_min), 1e-9)
    y_span = max(float(y_max - y_min), 1e-9)
    return (
        float(x_min - 0.06 * x_span),
        float(x_max + 0.06 * x_span),
        float(y_min - 0.06 * y_span),
        float(y_max + 0.06 * y_span),
    )


def _comparison_svg(
    coordinates: Mapping[str, np.ndarray],
    arrays: Mapping[str, np.ndarray],
    sample_indices: np.ndarray,
    *,
    method: str,
    color_by: str,
    explained: Sequence[float] | None = None,
) -> bytes:
    names = list(coordinates)
    panel_width = 430
    panel_height = 430
    gap = 30
    margin_left = 62
    margin_top = 58
    margin_bottom = 72
    width = margin_left + len(names) * panel_width + max(0, len(names) - 1) * gap + 24
    height = margin_top + panel_height + margin_bottom
    root = ET.Element(
        f"{{{_SVG_NAMESPACE}}}svg",
        {
            "width": str(width),
            "height": str(height),
            "viewBox": f"0 0 {width} {height}",
            "role": "img",
            "aria-labelledby": "figure-title figure-description",
        },
    )
    title = _svg_parent(root, "title", id="figure-title")
    title.text = f"{method.upper()} latent comparison"
    description = _svg_parent(root, "desc", id="figure-description")
    description.text = (
        "Shared-coordinate scatter plots for source, target, and predicted latents. "
        f"Points are colored by {color_by}."
    )
    _svg_parent(
        root,
        "rect",
        x="0",
        y="0",
        width=str(width),
        height=str(height),
        fill="#ffffff",
    )
    _svg_text(root, 24, 30, f"{method.upper()} latent comparison", size=20)
    x_min, x_max, y_min, y_max = _shared_bounds(coordinates)
    color_values = np.asarray(
        [_color_value(arrays, row_index) for row_index in range(len(sample_indices))],
        dtype=np.float64,
    )
    finite_colors = color_values[np.isfinite(color_values)]
    if finite_colors.size:
        color_min = float(finite_colors.min())
        color_max = float(finite_colors.max())
    else:
        color_min, color_max = 0.0, 0.0
    color_span = max(color_max - color_min, 1e-12)
    group_titles = {
        "z_t": "Source z_t",
        "target": "Target z_t+k",
        "prediction": "Prediction",
    }
    for panel_index, name in enumerate(names):
        left = margin_left + panel_index * (panel_width + gap)
        top = margin_top
        plot_width = panel_width - margin_left - 18
        plot_height = panel_height - 38
        _svg_text(
            root,
            left + plot_width / 2,
            top - 18,
            group_titles.get(name, name),
            size=15,
            anchor="middle",
        )
        if method == "pca" and explained is not None:
            _svg_text(
                root,
                left + plot_width / 2,
                top - 2,
                f"Explained variance: {explained[0]:.1%}, {explained[1]:.1%}",
                size=10,
                anchor="middle",
            )
        for tick in np.linspace(0.0, 1.0, 6):
            x = left + tick * plot_width
            y = top + (1.0 - tick) * plot_height
            _svg_parent(
                root,
                "line",
                x1=f"{x:.2f}",
                y1=f"{top:.2f}",
                x2=f"{x:.2f}",
                y2=f"{top + plot_height:.2f}",
                stroke="#e0e0e0",
                **{"stroke-width": "1"},
            )
            _svg_parent(
                root,
                "line",
                x1=f"{left:.2f}",
                y1=f"{y:.2f}",
                x2=f"{left + plot_width:.2f}",
                y2=f"{y:.2f}",
                stroke="#e0e0e0",
                **{"stroke-width": "1"},
            )
            _svg_text(
                root,
                x,
                top + plot_height + 18,
                _number(x_min + tick * (x_max - x_min)),
                size=9,
                anchor="middle",
            )
            _svg_text(
                root,
                left - 8,
                y + 3,
                _number(y_max - tick * (y_max - y_min)),
                size=9,
                anchor="end",
            )
        _svg_text(
            root,
            left + plot_width / 2,
            top + plot_height + 40,
            "PC1" if method == "pca" else "t-SNE 1",
            size=11,
            anchor="middle",
        )
        _svg_text(
            root,
            left - 48,
            top + plot_height / 2,
            "PC2" if method == "pca" else "t-SNE 2",
            size=11,
            anchor="middle",
        )
        points = coordinates[name]
        for row_index, point in enumerate(points):
            x = left + (float(point[0]) - x_min) / (x_max - x_min) * plot_width
            y = top + (1.0 - (float(point[1]) - y_min) / (y_max - y_min)) * plot_height
            original_index = int(sample_indices[row_index])
            raw_color = color_values[row_index]
            normalized = (
                (raw_color - color_min) / color_span if np.isfinite(raw_color) else 0.5
            )
            circle = _svg_parent(
                root,
                "circle",
                cx=f"{x:.2f}",
                cy=f"{y:.2f}",
                r="3.2",
                fill=_mix_color(float(normalized)),
                opacity="0.78",
            )
            point_title = _svg_parent(circle, "title")
            label = _point_label(arrays, row_index)
            point_title.text = (
                f"sample={original_index}; {color_by}={raw_color:.5g}; label={label}"
            )
    legend_y = height - 28
    _svg_text(root, 24, legend_y, f"Color: {color_by}", size=11)
    if finite_colors.size:
        for step in range(40):
            _svg_parent(
                root,
                "rect",
                x=str(110 + step * 8),
                y=str(legend_y - 11),
                width="8",
                height="12",
                fill=_mix_color(step / 39),
            )
        _svg_text(root, 110, legend_y + 16, _number(color_min), size=9)
        _svg_text(root, 430, legend_y + 16, _number(color_max), size=9, anchor="end")
    else:
        _svg_text(root, 110, legend_y, "no scalar color array supplied", size=11)
    buffer = io.BytesIO()
    ET.ElementTree(root).write(buffer, encoding="utf-8", xml_declaration=True)
    return buffer.getvalue()


def _projection_csv(
    coordinates: Mapping[str, np.ndarray],
    arrays: Mapping[str, np.ndarray],
    sample_indices: np.ndarray,
    *,
    method: str,
) -> dict[str, bytes]:
    outputs: dict[str, bytes] = {}
    color_by = _color_by(arrays)
    for name, points in coordinates.items():
        rows = []
        for row_index, point in enumerate(points):
            original_index = int(sample_indices[row_index])
            rows.append(
                {
                    "group": name,
                    "sample_index": original_index,
                    "component_1": float(point[0]),
                    "component_2": float(point[1]),
                    "color_by": color_by,
                    "color_value": _color_value(arrays, row_index),
                    "label": _point_label(arrays, row_index),
                    "horizon": float(arrays["horizon"][row_index])
                    if "horizon" in arrays
                    else None,
                    "uncertainty": float(arrays["uncertainty"][row_index])
                    if "uncertainty" in arrays
                    else None,
                    "error": float(arrays["error"][row_index])
                    if "error" in arrays
                    else None,
                }
            )
        outputs[f"{method}-{name}.csv"] = _csv_bytes(
            (
                "group",
                "sample_index",
                "component_1",
                "component_2",
                "color_by",
                "color_value",
                "label",
                "horizon",
                "uncertainty",
                "error",
            ),
            rows,
        )
    return outputs


def _matrix_heatmap_svg(
    title: str,
    column_labels: Sequence[str],
    row_labels: Sequence[str],
    values: np.ndarray,
    *,
    x_label: str,
    value_label: str,
) -> bytes:
    rows, columns = values.shape
    cell_width = 74
    cell_height = 58
    left = 190
    top = 70
    width = left + columns * cell_width + 40
    height = top + rows * cell_height + 70
    root = ET.Element(
        f"{{{_SVG_NAMESPACE}}}svg",
        {
            "width": str(width),
            "height": str(height),
            "viewBox": f"0 0 {width} {height}",
            "role": "img",
        },
    )
    svg_title = _svg_parent(root, "title")
    svg_title.text = title
    _svg_text(root, 20, 30, title, size=18)
    _svg_text(
        root, 20, 49, "Color is normalized independently within each row.", size=10
    )
    for column_index, label in enumerate(column_labels):
        _svg_text(
            root,
            left + (column_index + 0.5) * cell_width,
            top - 10,
            label,
            size=10,
            anchor="middle",
        )
    for row_index, label in enumerate(row_labels):
        y = top + row_index * cell_height
        _svg_text(
            root, left - 10, y + cell_height / 2 + 4, label, size=10, anchor="end"
        )
        row_values = values[row_index]
        minimum = float(np.min(row_values))
        maximum = float(np.max(row_values))
        span = max(maximum - minimum, 1e-12)
        for column_index, value in enumerate(row_values):
            x = left + column_index * cell_width
            color = _mix_color((float(value) - minimum) / span)
            _svg_parent(
                root,
                "rect",
                x=str(x + 1),
                y=str(y + 1),
                width=str(cell_width - 2),
                height=str(cell_height - 2),
                fill=color,
            )
            _svg_text(
                root,
                x + cell_width / 2,
                y + cell_height / 2 + 4,
                _number(float(value)),
                size=9,
                anchor="middle",
                fill="#ffffff" if (float(value) - minimum) / span > 0.6 else "#263238",
            )
    _svg_text(
        root,
        left + columns * cell_width / 2,
        height - 28,
        x_label,
        size=11,
        anchor="middle",
    )
    _svg_text(
        root, 16, top + rows * cell_height / 2, value_label, size=11, anchor="middle"
    )
    buffer = io.BytesIO()
    ET.ElementTree(root).write(buffer, encoding="utf-8", xml_declaration=True)
    return buffer.getvalue()


def _horizon_heatmap(
    arrays: Mapping[str, np.ndarray],
) -> tuple[dict[str, bytes], dict[str, Any]]:
    if "uncertainty" not in arrays or "horizon" not in arrays:
        return {}, {
            "status": "missing_arrays",
            "detail": "uncertainty and horizon arrays are required",
        }
    horizons = np.unique(arrays["horizon"])
    if len(horizons) > 32:
        return {}, {
            "status": "too_many_categories",
            "detail": "horizon heatmap supports at most 32 distinct horizons",
        }
    metrics = ["uncertainty"]
    metrics.extend(
        name
        for name in ("aleatoric", "manifold_drift", "error", "cosine")
        if name in arrays
    )
    rows = []
    values = np.zeros((len(metrics), len(horizons)), dtype=np.float64)
    labels = []
    for horizon_index, horizon in enumerate(horizons):
        selected = arrays["horizon"] == horizon
        row: dict[str, Any] = {"horizon": float(horizon), "count": int(selected.sum())}
        for metric in metrics:
            value = float(np.mean(arrays[metric][selected]))
            row[f"mean_{metric}"] = value
            values[metrics.index(metric), horizon_index] = value
        rows.append(row)
    for metric in metrics:
        column = np.asarray([row[f"mean_{metric}"] for row in rows])
        labels.append(f"{metric} [{column.min():.3g}, {column.max():.3g}]")
    csv_fields = ("horizon", "count") + tuple(f"mean_{metric}" for metric in metrics)
    svg = _matrix_heatmap_svg(
        "Uncertainty by planning horizon",
        [
            str(int(value)) if float(value).is_integer() else _number(float(value))
            for value in horizons
        ],
        labels,
        values,
        x_label="Planning horizon k",
        value_label="Mean value",
    )
    return {
        "uncertainty-by-horizon.csv": _csv_bytes(csv_fields, rows),
        "uncertainty-by-horizon.svg": svg,
    }, {
        "status": "generated",
        "horizons": [float(value) for value in horizons],
        "metrics": metrics,
        "sample_count": len(arrays["horizon"]),
    }


def _error_heatmap(
    arrays: Mapping[str, np.ndarray], *, bins: int = 12
) -> tuple[dict[str, bytes], dict[str, Any]]:
    if "uncertainty" not in arrays or "error" not in arrays:
        return {}, {
            "status": "missing_arrays",
            "detail": "uncertainty and error arrays are required",
        }
    uncertainty = np.asarray(arrays["uncertainty"], dtype=np.float64)
    error = np.asarray(arrays["error"], dtype=np.float64)
    counts, x_edges, y_edges = np.histogram2d(uncertainty, error, bins=bins)
    rows = []
    for x_index in range(bins):
        for y_index in range(bins):
            rows.append(
                {
                    "uncertainty_lower": float(x_edges[x_index]),
                    "uncertainty_upper": float(x_edges[x_index + 1]),
                    "error_lower": float(y_edges[y_index]),
                    "error_upper": float(y_edges[y_index + 1]),
                    "count": int(counts[x_index, y_index]),
                }
            )
    column_labels = [f"{x_edges[index]:.2g}" for index in range(bins)]
    row_labels = [f"{y_edges[index]:.2g}" for index in range(bins)]
    values = np.log1p(counts.T)
    svg = _matrix_heatmap_svg(
        "Uncertainty versus prediction error",
        column_labels,
        row_labels,
        values,
        x_label="Predicted uncertainty (bin lower edge)",
        value_label="L2 prediction error (bin lower edge)",
    )
    correlation = None
    if len(uncertainty) >= 2 and np.std(uncertainty) > 0 and np.std(error) > 0:
        correlation = float(np.corrcoef(uncertainty, error)[0, 1])
        if not math.isfinite(correlation):
            correlation = None
    return {
        "uncertainty-error.csv": _csv_bytes(
            (
                "uncertainty_lower",
                "uncertainty_upper",
                "error_lower",
                "error_upper",
                "count",
            ),
            rows,
        ),
        "uncertainty-error.svg": svg,
    }, {
        "status": "generated",
        "bins": bins,
        "color": "log1p(count)",
        "sample_count": len(uncertainty),
        "pearson_correlation": correlation,
    }


def _write_bundle(output_dir: Path, files: Mapping[str, bytes]) -> None:
    output_dir = output_dir.resolve()
    if output_dir.exists():
        if not output_dir.is_dir():
            raise ValueError(f"output path is not a directory: {output_dir}")
        if any(output_dir.iterdir()):
            raise ValueError(f"output directory must be empty: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{output_dir.name}.tmp-", dir=output_dir.parent)
    )
    try:
        for name, data in files.items():
            (temporary / name).write_bytes(data)
        if output_dir.exists():
            output_dir.rmdir()
        temporary.replace(output_dir)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def compile_figure_bundle(
    arrays: Mapping[str, np.ndarray],
    output_dir: str | Path,
    *,
    source: Mapping[str, Any] | None = None,
    provenance: Mapping[str, Any] | None = None,
    methods: Sequence[str] = FIGURE_METHODS,
    max_points: int = 2000,
    seed: int = 0,
    perplexity: float = 30,
    require_tsne: bool = False,
    generator_argv: Sequence[str] | None = None,
) -> dict[str, Any]:
    requested_methods = tuple(methods)
    if not requested_methods or len(set(requested_methods)) != len(requested_methods):
        raise ValueError(
            "methods must be a non-empty unique subset of pca, tsne, heatmap"
        )
    if any(method not in FIGURE_METHODS for method in requested_methods):
        raise ValueError("methods must contain only pca, tsne, or heatmap")
    if (
        isinstance(max_points, bool)
        or not isinstance(max_points, int)
        or max_points < 2
    ):
        raise ValueError("max-points must be an integer of at least two")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if isinstance(perplexity, bool) or not isinstance(perplexity, (int, float)):
        raise TypeError("perplexity must be a positive finite number")
    if not math.isfinite(float(perplexity)) or float(perplexity) <= 0:
        raise ValueError("perplexity must be a positive finite number")
    normalized = _validate_arrays(arrays)
    input_metadata = dict(provenance or {})
    input_evidence_status = input_metadata.get("evidence_status", "unverified")
    if input_evidence_status not in RELEASE_EVIDENCE_STATUSES:
        raise ValueError(f"unsupported evidence_status: {input_evidence_status}")
    if source and source.get("kind") == "npz":
        metadata: dict[str, Any] = {"input_provenance": input_metadata}
    else:
        metadata = input_metadata
    metadata["input_evidence_status"] = input_evidence_status
    evidence_status = "unverified"
    metadata["evidence_status"] = evidence_status
    sample_count = len(normalized["target"])
    positions = _sample_indices(sample_count, max_points, seed)
    original_indices = normalized.get("sample_index", np.arange(sample_count))
    sample_indices = original_indices[positions]
    selected = {name: value[positions] for name, value in normalized.items()}
    files: dict[str, bytes] = {}
    method_reports: dict[str, dict[str, Any]] = {}
    skipped: list[dict[str, str]] = []
    warnings: list[str] = []
    if input_evidence_status != evidence_status:
        warnings.append(
            f"Input evidence_status={input_evidence_status!r} is preserved only as provenance; generated figures are unverified."
        )
    if sample_count > max_points:
        warnings.append(
            "Figures use a deterministic seeded subsample; they do not depict every input sample."
        )
    if "uncertainty" in selected and "manifold_drift" not in selected:
        warnings.append(
            "manifold_drift is absent; uncertainty cannot be interpreted as dual uncertainty."
        )
    elif source and source.get("kind") == "checkpoint_cache":
        uncertainty_mode = metadata.get("uncertainty_mode")
        if uncertainty_mode == "deterministic_zero":
            warnings.append(
                "Deterministic model: uncertainty and manifold drift are zero by definition."
            )
        elif metadata.get("use_manifold") is False:
            components = (
                "aleatoric and epistemic"
                if isinstance(uncertainty_mode, str)
                and uncertainty_mode.startswith("ensemble_")
                else "aleatoric"
            )
            warnings.append(
                f"Manifold drift was not fitted; uncertainty includes {components} variance only."
            )
    if "prediction" not in selected:
        skipped.append(
            {
                "method": "projection",
                "status": "missing_arrays",
                "detail": "prediction array is absent",
            }
        )
    color_by = _color_by(selected)

    if "pca" in requested_methods:
        matrices = {
            name: _flatten_latents(selected[name])
            for name in _LATENT_KEYS
            if name in selected
        }
        coordinates, pca_report = _pca_coordinates(matrices)
        files["pca-comparison.svg"] = _comparison_svg(
            coordinates,
            selected,
            sample_indices,
            method="pca",
            color_by=color_by,
            explained=pca_report["explained_variance_ratio"],
        )
        files.update(
            _projection_csv(coordinates, selected, sample_indices, method="pca")
        )
        pca_report.update(
            {
                "status": "generated",
                "groups": list(coordinates),
                "plotted_sample_count": len(sample_indices),
                "color_by": color_by,
            }
        )
        method_reports["pca"] = pca_report
    else:
        skipped.append({"method": "pca", "status": "not_requested"})

    if "tsne" in requested_methods:
        matrices = {
            name: _flatten_latents(selected[name])
            for name in _LATENT_KEYS
            if name in selected
        }
        pca_coordinates, _ = _pca_coordinates(matrices)
        combined_count = sum(value.shape[0] for value in matrices.values())
        resolved_perplexity = min(float(perplexity), float(combined_count - 1))
        if resolved_perplexity <= 0:
            resolved_perplexity = 1.0
        coordinates, tsne_report = _tsne_coordinates(
            matrices,
            pca_coordinates,
            seed=seed,
            perplexity=resolved_perplexity,
        )
        if float(perplexity) != resolved_perplexity:
            tsne_report["requested_perplexity"] = float(perplexity)
            warnings.append(
                f"t-SNE perplexity was reduced from {perplexity} to {resolved_perplexity:g} to fit the sample count."
            )
        if coordinates is None:
            skipped.append({"method": "tsne", **tsne_report})
            if require_tsne:
                raise ValueError(
                    f"required t-SNE export failed: {tsne_report['detail']}"
                )
        else:
            files["tsne-comparison.svg"] = _comparison_svg(
                coordinates,
                selected,
                sample_indices,
                method="tsne",
                color_by=color_by,
            )
            files.update(
                _projection_csv(coordinates, selected, sample_indices, method="tsne")
            )
            tsne_report.update(
                {
                    "groups": list(coordinates),
                    "plotted_sample_count": len(sample_indices),
                    "color_by": color_by,
                }
            )
        method_reports["tsne"] = tsne_report
    else:
        skipped.append({"method": "tsne", "status": "not_requested"})

    if "heatmap" in requested_methods:
        horizon_files, horizon_report = _horizon_heatmap(selected)
        error_files, error_report = _error_heatmap(selected)
        files.update(horizon_files)
        files.update(error_files)
        method_reports["heatmap"] = {
            "status": "generated" if horizon_files or error_files else "missing_arrays",
            "by_horizon": horizon_report,
            "uncertainty_error": error_report,
        }
        if not horizon_files:
            skipped.append({"method": "heatmap-by-horizon", **horizon_report})
        if not error_files:
            skipped.append({"method": "heatmap-uncertainty-error", **error_report})
    else:
        skipped.append({"method": "heatmap", "status": "not_requested"})

    files["figure-data.npz"] = _npz_bytes(
        {**selected, "sample_index": sample_indices}, metadata
    )
    summary: dict[str, Any] = {
        "schema_version": FIGURE_SCHEMA_VERSION,
        "title": "Latent representation and uncertainty figures",
        "evidence_status": evidence_status,
        "scientific_eligibility": "not_established_by_figure_export",
        "source": dict(source or {}),
        "provenance": metadata,
        "generator_argv": list(generator_argv or []),
        "runtime": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "torch": torch.__version__,
        },
        "sample_count": sample_count,
        "plotted_sample_count": len(sample_indices),
        "sampling": {
            "method": "seeded_random_without_replacement"
            if sample_count > max_points
            else "all_samples",
            "max_points": max_points,
            "seed": seed,
            "sample_indices_sha256": hashlib.sha256(
                sample_indices.astype("<i8").tobytes()
            ).hexdigest(),
        },
        "color_by": color_by,
        "methods": method_reports,
        "skipped": skipped,
        "warnings": warnings,
        "passed": True,
    }
    files["figure-summary.json"] = _json_bytes(summary)
    checksum_lines = [
        f"{hashlib.sha256(data).hexdigest()}  {name}"
        for name, data in sorted(files.items())
    ]
    files["SHA256SUMS"] = ("\n".join(checksum_lines) + "\n").encode("utf-8")
    summary["outputs"] = sorted(files)
    files["figure-summary.json"] = _json_bytes(summary)
    checksum_lines = [
        f"{hashlib.sha256(data).hexdigest()}  {name}"
        for name, data in sorted(files.items())
        if name != "SHA256SUMS"
    ]
    files["SHA256SUMS"] = ("\n".join(checksum_lines) + "\n").encode("utf-8")
    _write_bundle(Path(output_dir), files)
    return summary


def export_figures_from_npz(
    input_path: str | Path,
    output_dir: str | Path,
    **kwargs: Any,
) -> dict[str, Any]:
    arrays, metadata, digest = load_figure_data(input_path)
    source = {
        "kind": "npz",
        "path": str(Path(input_path).resolve()),
        "sha256": digest,
    }
    return compile_figure_bundle(
        arrays,
        output_dir,
        source=source,
        provenance=metadata,
        **kwargs,
    )


def _label_values(value: Any, count: int) -> list[str]:
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if not isinstance(value, (list, tuple)) or len(value) != count:
        raise ValueError("cache labels must align with the figure batch")
    return [str(item) for item in value]


def collect_checkpoint_figure_data(
    checkpoint_path: str | Path,
    cache_path: str | Path,
    *,
    split: str = "test",
    reference_cache: str | Path | None = None,
    max_points: int = 2000,
    batch_size: int = 64,
    num_workers: int = 0,
    seed: int = 0,
    device: str | torch.device = "cpu",
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    if split not in ("train", "calibration", "test"):
        raise ValueError("split must be train, calibration, or test")
    if (
        isinstance(max_points, bool)
        or not isinstance(max_points, int)
        or max_points < 2
    ):
        raise ValueError("max-points must be an integer of at least two")
    if batch_size < 1 or num_workers < 0:
        raise ValueError("batch-size must be positive; num-workers nonnegative")
    set_seed(seed)
    resolved_device = torch.device(device)
    checkpoint = Path(checkpoint_path).resolve()
    cache = Path(cache_path).resolve()
    reference = Path(reference_cache).resolve() if reference_cache is not None else None
    checkpoint_identity = _path_identity(checkpoint)
    cache_identity = _path_identity(cache)
    reference_identity = _path_identity(reference) if reference is not None else None
    payload = load_checkpoint(checkpoint, device=resolved_device)
    metadata = payload.get("metadata", {})
    if not isinstance(metadata, dict):
        raise TypeError("checkpoint metadata must be an object")
    if "model_config" not in metadata or "data_config" not in metadata:
        raise ValueError(
            "checkpoint metadata must include model_config and data_config"
        )
    model_config = ModelConfig(**metadata["model_config"])
    data_config = DataConfig(**metadata["data_config"])
    if data_config.max_horizon != model_config.max_horizon:
        raise ValueError("checkpoint data and model max horizons do not match")
    if any(horizon > model_config.max_horizon for horizon in data_config.horizons):
        raise ValueError("checkpoint contains horizons above the model max horizon")
    manifest = load_cache_manifest(cache)
    if (
        manifest.latent_tokens != model_config.latent_tokens
        or manifest.latent_dim != model_config.latent_dim
        or manifest.action_dim != model_config.action_dim
    ):
        raise ValueError("figure cache dimensions do not match the checkpoint")
    model = JumpPredictor(model_config).to(resolved_device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    manifold_index = None
    if reference is not None:
        reference_manifest = load_cache_manifest(reference)
        if (
            reference_manifest.latent_tokens != model_config.latent_tokens
            or reference_manifest.latent_dim != model_config.latent_dim
        ):
            raise ValueError(
                "reference cache latent dimensions do not match the checkpoint"
            )
        manifold_index = (
            fit_manifold_index_from_cache(
                reference,
                max_reference_states=10_000,
                chunk_size=4096,
                seed=seed,
                device=resolved_device,
                split="train",
            )
            if not model_config.deterministic
            else None
        )
    dataset = ShardedLatentDataset(
        cache,
        data_config,
        seed=seed,
        shuffle=True,
        split=split,
    )
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=num_workers)
    collected: dict[str, list[np.ndarray]] = {
        name: []
        for name in (
            "z_t",
            "target",
            "prediction",
            "uncertainty",
            "aleatoric",
            "epistemic",
            "manifold_drift",
            "error",
            "cosine",
            "horizon",
        )
    }
    labels: dict[str, list[str]] = {
        name: [] for name in _STRING_SAMPLE_KEYS if name != "regime"
    }
    count = 0
    exhausted = True
    with torch.inference_mode():
        for batch in loader:
            batch_size_actual = int(batch["z_t"].shape[0])
            take = min(batch_size_actual, max_points - count)
            tensor_batch = {
                name: value[:take].to(resolved_device)
                for name, value in batch.items()
                if isinstance(value, torch.Tensor)
            }
            prediction = model(
                tensor_batch["z_t"],
                tensor_batch["actions"],
                tensor_batch["action_mask"],
                tensor_batch["horizon"],
            )
            target = tensor_batch["z_target"]
            drift = (
                manifold_index.cosine_drift(prediction.mu)
                if manifold_index is not None
                else torch.zeros(
                    prediction.mu.shape[0],
                    device=prediction.mu.device,
                    dtype=prediction.mu.dtype,
                )
            )
            if model_config.deterministic:
                aleatoric = torch.zeros_like(drift)
                epistemic = torch.zeros_like(drift)
            elif prediction.members:
                member_variances = torch.stack(
                    [member.log_var.exp() for member in prediction.members]
                )
                member_mus = torch.stack([member.mu for member in prediction.members])
                aleatoric_by_dimension = member_variances.mean(dim=0)
                epistemic_by_dimension = member_mus.var(dim=0, unbiased=False)
                total_by_dimension = aleatoric_by_dimension + epistemic_by_dimension
                bounded_scale = prediction.log_var.exp() / total_by_dimension
                aleatoric = (aleatoric_by_dimension * bounded_scale).mean(dim=(1, 2))
                epistemic = (epistemic_by_dimension * bounded_scale).mean(dim=(1, 2))
            else:
                aleatoric = prediction.log_var.exp().mean(dim=(1, 2))
                epistemic = torch.zeros_like(aleatoric)
            uncertainty = model.uncertainty(prediction, manifold_index)
            cosine = torch.nn.functional.cosine_similarity(
                prediction.mu.flatten(1), target.flatten(1), dim=-1
            )
            values = {
                "z_t": tensor_batch["z_t"],
                "target": target,
                "prediction": prediction.mu,
                "uncertainty": uncertainty,
                "aleatoric": aleatoric,
                "epistemic": epistemic,
                "manifold_drift": drift,
                "error": torch.linalg.vector_norm(prediction.mu - target, dim=(1, 2)),
                "cosine": cosine,
                "horizon": tensor_batch["horizon"],
            }
            for name, value in values.items():
                collected[name].append(value.detach().cpu().numpy())
            labels["cluster_id"].extend(
                _label_values(batch["cluster_id"], batch_size_actual)[:take]
            )
            labels["trajectory_id"].extend(
                _label_values(batch["trajectory_id"], batch_size_actual)[:take]
            )
            count += take
            if count >= max_points:
                exhausted = False
                break
    if count == 0:
        raise ValueError("figure cache split contains no valid samples")
    source_identities = [
        ("checkpoint", checkpoint, checkpoint_identity),
        ("cache", cache, cache_identity),
    ]
    if reference is not None and reference_identity is not None:
        source_identities.append(("reference cache", reference, reference_identity))
    for label, path, identity in source_identities:
        if _path_identity(path) != identity:
            raise ValueError(f"source {label} changed while figure data were collected")
    arrays = {
        name: np.concatenate(values, axis=0) for name, values in collected.items()
    }
    arrays.update(
        {name: np.asarray(values, dtype=str) for name, values in labels.items()}
    )
    if model_config.deterministic:
        uncertainty_mode = "deterministic_zero"
    elif model_config.ensemble_size > 1:
        uncertainty_mode = (
            "ensemble_dual"
            if manifold_index is not None
            else "ensemble_aleatoric_epistemic"
        )
    else:
        uncertainty_mode = "dual" if manifold_index is not None else "aleatoric_only"
    provenance: dict[str, Any] = {
        "checkpoint_identity": checkpoint_identity,
        "cache_identity": cache_identity,
        "reference_cache_identity": reference_identity,
        "checkpoint_path": str(checkpoint),
        "cache_path": str(cache),
        "reference_cache_path": str(reference) if reference is not None else None,
        "cache_manifest_json": json.dumps(asdict(manifest), sort_keys=True),
        "model_config_json": json.dumps(asdict(model_config), sort_keys=True),
        "data_config_json": json.dumps(asdict(data_config), sort_keys=True),
        "split": split,
        "device": str(resolved_device),
        "use_manifold": manifold_index is not None,
        "uncertainty_mode": uncertainty_mode,
        "ensemble_variance_allocation": (
            "proportional_to_clamped_total" if model_config.ensemble_size > 1 else None
        ),
        "manifold_weight": model_config.manifold_weight,
        "sampling": {
            "method": "seeded_shuffled_cache_prefix",
            "seed": seed,
            "max_points": max_points,
            "collected_count": count,
            "complete_split": exhausted,
        },
        "evidence_status": "unverified",
    }
    return arrays, provenance
