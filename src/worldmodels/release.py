from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import platform
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

RELEASE_SCHEMA_VERSION = 1
RELEASE_EVIDENCE_STATUSES = (
    "research_complete",
    "comparison_eligible_not_research_complete",
    "smoke_only",
    "smoke_only_canary",
    "unverified",
)
RELEASE_OUTPUT_FILES = (
    "release-summary.json",
    "ablation-table.csv",
    "ablation-table.md",
    "ablation-table.tex",
    "failures.csv",
    "failure-analysis.md",
    "manuscript.md",
    "commands.json",
    "SHA256SUMS",
)
_TABLE_METRICS = (
    "success_rate",
    "mean_steps",
    "mean_reward",
    "mean_decision_ms",
    "mean_decision_flops",
    "mean_planner_flops",
    "mean_encoder_flops",
    "mean_forward_passes",
)
_MARKDOWN_COLUMNS = (
    "success_rate",
    "mean_decision_ms",
    "mean_decision_flops",
    "mean_forward_passes",
)
_LATEX_COLUMNS = (
    "success_rate",
    "mean_decision_ms",
    "mean_decision_flops",
    "mean_forward_passes",
)
_COLUMN_LABELS = {
    "success_rate": "Success rate",
    "mean_steps": "Steps",
    "mean_reward": "Reward",
    "mean_decision_ms": "Decision ms",
    "mean_decision_flops": "Decision FLOPs",
    "mean_planner_flops": "Planner FLOPs",
    "mean_encoder_flops": "Encoder FLOPs",
    "mean_forward_passes": "Forward passes",
}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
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


def _parse_json_bytes(data: bytes, path: Path) -> dict[str, Any]:
    try:
        value = json.loads(
            data.decode("utf-8"),
            parse_constant=_reject_json_constant,
            object_pairs_hook=_unique_json_object,
        )
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read valid JSON from {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise TypeError(f"JSON root must be an object: {path}")
    return value


def _read_json_object(path: Path) -> dict[str, Any]:
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise ValueError(f"cannot read JSON from {path}: {exc}") from exc
    return _parse_json_bytes(data, path)


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _finite_number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _evidence_status(spec: Mapping[str, Any], report: Mapping[str, Any]) -> str:
    explicit = spec.get("evidence_status")
    if explicit is None:
        explicit = report.get("evidence_status")
    if explicit is not None:
        if not isinstance(explicit, str) or explicit not in RELEASE_EVIDENCE_STATUSES:
            raise ValueError(f"unsupported evidence_status: {explicit}")
        return explicit
    scientific_status = report.get("scientific_status")
    if (
        scientific_status == "eligible_compute_matched_comparison"
        and report.get("scientific_comparison_eligible") is True
        and not report.get("errors")
        and not report.get("comparison_blocker")
    ):
        return "comparison_eligible_not_research_complete"
    return "unverified"


def _normalize_commands(value: object) -> list[dict[str, str]]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise TypeError("commands must be a list")
    normalized = []
    for index, command in enumerate(value):
        if not isinstance(command, dict):
            raise TypeError(f"commands[{index}] must be an object")
        argv = command.get("argv")
        if (
            not isinstance(argv, list)
            or not argv
            or any(not isinstance(part, str) or not part for part in argv)
        ):
            raise ValueError(f"commands[{index}].argv must contain non-empty strings")
        cwd = command.get("cwd", ".")
        description = command.get("description", "")
        if not isinstance(cwd, str) or not cwd:
            raise ValueError(f"commands[{index}].cwd must be a non-empty string")
        if not isinstance(description, str):
            raise TypeError(f"commands[{index}].description must be a string")
        normalized.append({"argv": argv, "cwd": cwd, "description": description})
    return normalized


def _provenance_for_report(report: Mapping[str, Any]) -> dict[str, Any]:
    keys = (
        "signature",
        "checkpoint_identity",
        "encoder_checkpoint_identity",
        "pooler_checkpoint_identity",
        "reference_cache_identity",
        "data_protocol",
        "compute_profile_version",
        "compute_scope",
        "compute_flop_backend",
        "scientific_status",
    )
    return {key: report[key] for key in keys if key in report}


def _load_inputs(
    manifest: Mapping[str, Any], manifest_path: Path
) -> list[dict[str, Any]]:
    inputs = manifest.get("inputs")
    if not isinstance(inputs, list) or not inputs:
        raise ValueError("manifest inputs must be a non-empty list")
    loaded = []
    labels: set[str] = set()
    for index, spec in enumerate(inputs):
        if not isinstance(spec, dict):
            raise TypeError(f"inputs[{index}] must be an object")
        raw_path = spec.get("path")
        role = spec.get("role", "other")
        if not isinstance(raw_path, str) or not raw_path:
            raise ValueError(f"inputs[{index}].path must be a non-empty string")
        if role not in {"sweep", "evaluation", "audit", "diagnostic", "other"}:
            raise ValueError(f"inputs[{index}].role is unsupported: {role}")
        path = Path(raw_path)
        if not path.is_absolute():
            path = manifest_path.parent / path
        path = path.resolve()
        if not path.is_file():
            raise ValueError(f"input file does not exist: {path}")
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise ValueError(f"cannot read input file {path}: {exc}") from exc
        report = _parse_json_bytes(data, path)
        label = spec.get("label", path.stem)
        if not isinstance(label, str) or not label.strip():
            raise ValueError(f"inputs[{index}].label must be a non-empty string")
        if label in labels:
            raise ValueError(f"input labels must be unique: {label}")
        labels.add(label)
        loaded.append(
            {
                "label": label,
                "role": role,
                "path": str(path),
                "sha256": hashlib.sha256(data).hexdigest(),
                "evidence_status": _evidence_status(spec, report),
                "provenance": _provenance_for_report(report),
                "report": report,
            }
        )
    return loaded


def _summary_for_row(row: Mapping[str, Any]) -> Mapping[str, Any]:
    report = row.get("report", row)
    summary = report.get("summary", {}) if isinstance(report, Mapping) else {}
    return summary if isinstance(summary, Mapping) else {}


def _seed_for_row(row: Mapping[str, Any]) -> int | str:
    seed = row.get("seed")
    if seed is None and isinstance(row.get("report"), Mapping):
        seed = row["report"].get("seed")
    if isinstance(seed, bool) or not isinstance(seed, (int, str)):
        return "unknown"
    return seed


def _scope_for_row(
    row_report: Mapping[str, Any], fallback_report: Mapping[str, Any], label: str
) -> str:
    signature = fallback_report.get("signature", {})
    if not isinstance(signature, Mapping):
        signature = {}
    scope: list[str] = []
    benchmark = row_report.get("benchmark", signature.get("benchmark"))
    if isinstance(benchmark, str) and benchmark:
        scope.append(benchmark)
    environment = (
        row_report.get("env_name")
        or row_report.get("env")
        or signature.get("env_name")
        or signature.get("env")
    )
    if isinstance(environment, str) and environment:
        scope.append(environment)
    task_ids = row_report.get("task_ids", signature.get("task_ids"))
    tasks = row_report.get("tasks", signature.get("tasks"))
    task_values = task_ids if isinstance(task_ids, list) and task_ids else tasks
    if isinstance(task_values, list) and task_values:
        scope.append("tasks=" + ",".join(str(task) for task in task_values))
    return "/".join(scope) if scope else label


def _extract_rows(inputs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in inputs:
        if item["role"] not in {"sweep", "evaluation"}:
            continue
        report = item["report"]
        candidates = report.get("runs", [report])
        if not isinstance(candidates, list):
            raise TypeError(f"runs must be a list for input {item['label']}")
        for candidate in candidates:
            if not isinstance(candidate, Mapping):
                raise TypeError(f"run rows must be objects for input {item['label']}")
            row_report = candidate.get("report", report)
            if not isinstance(row_report, Mapping):
                raise TypeError(f"run report must be an object for input {item['label']}")
            method = candidate.get("preset", row_report.get("preset", item["label"]))
            if not isinstance(method, str) or not method.strip():
                raise ValueError(f"run preset must be a non-empty string: {item['label']}")
            seed = _seed_for_row(candidate)
            summary = _summary_for_row(candidate)
            episodes = row_report.get("episodes")
            if not isinstance(episodes, list):
                episodes = row_report.get("results", [])
            if not isinstance(episodes, list):
                raise TypeError(f"episodes must be a list for input {item['label']}")
            rows.append(
                {
                    "method": method,
                    "scope": _scope_for_row(row_report, report, item["label"]),
                    "seed": seed,
                    "evidence_status": item["evidence_status"],
                    "source": item["label"],
                    "summary": dict(summary),
                    "confidence_intervals": row_report.get("confidence_intervals", {}),
                    "provenance": _provenance_for_report({**report, **row_report}),
                    "episodes": episodes,
                }
            )
    return rows


def _aggregate_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["method"]), str(row["scope"]))].append(row)
    aggregates = []
    for method, scope in sorted(grouped):
        method_rows = grouped[(method, scope)]
        aggregate: dict[str, Any] = {
            "method": method,
            "scope": scope,
            "evidence_status": " | ".join(
                sorted({str(row["evidence_status"]) for row in method_rows})
            ),
            "seeds": sorted(
                {str(row["seed"]) for row in method_rows},
                key=lambda value: (not value.isdigit(), int(value) if value.isdigit() else value),
            ),
            "n_runs": len(method_rows),
        }
        for metric in _TABLE_METRICS:
            values = [
                number
                for row in method_rows
                if (number := _finite_number(row["summary"].get(metric))) is not None
            ]
            aggregate[f"{metric}_mean"] = float(np.mean(values)) if values else None
            aggregate[f"{metric}_std"] = (
                float(np.std(values, ddof=0)) if len(values) > 1 else (0.0 if values else None)
            )
            aggregate[f"{metric}_n"] = len(values)
        aggregates.append(aggregate)
    return aggregates


def _format_metric(value: object, digits: int = 3) -> str:
    number = _finite_number(value)
    return "—" if number is None else f"{number:.{digits}f}"


def _mean_std(row: Mapping[str, Any], metric: str, digits: int = 3) -> str:
    mean = row.get(f"{metric}_mean")
    std = row.get(f"{metric}_std")
    if mean is None:
        return "—"
    rendered = _format_metric(mean, digits) if std is None else (
        f"{_format_metric(mean, digits)} ± {_format_metric(std, digits)}"
    )
    count = int(row.get(f"{metric}_n", 0))
    if count < len(row["seeds"]):
        rendered += f" [n={count}]"
    return rendered


def _latex_mean_std(row: Mapping[str, Any], metric: str, digits: int = 3) -> str:
    return (
        _mean_std(row, metric, digits)
        .replace("±", r"$\pm$")
        .replace("—", "--")
    )


def _csv_text(fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> str:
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
    return buffer.getvalue()


def _ablation_markdown(aggregates: Sequence[Mapping[str, Any]]) -> str:
    lines = [
        "# Ablation table",
        "",
        (
            "Values are mean ± population standard deviation across available seeds. "
            "Missing metrics are shown as — and are not treated as zero."
        ),
        "",
        "| Method | Scope | Evidence status | Seeds | "
        + " | ".join(_COLUMN_LABELS[metric] for metric in _MARKDOWN_COLUMNS)
        + " |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in aggregates:
        lines.append(
            f"| {_markdown_escape(row['method'])} | {_markdown_escape(row['scope'])} | "
            f"{_markdown_escape(row['evidence_status'])} | {len(row['seeds'])} | "
            + " | ".join(
                _mean_std(row, metric, 3 if metric != "mean_decision_flops" else 0)
                for metric in _MARKDOWN_COLUMNS
            )
            + " |"
        )
    if not aggregates:
        lines.extend(["", "No evaluation rows were supplied; no results are claimed."])
    return "\n".join(lines) + "\n"


def _latex_escape(value: object) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(character, character) for character in str(value))


def _ablation_latex(aggregates: Sequence[Mapping[str, Any]]) -> str:
    lines = [
        r"\begin{tabular}{l l l r" + " r" * len(_LATEX_COLUMNS) + "}",
        r"\hline",
        "Method & Scope & Evidence status & Seeds & "
        + " & ".join(_COLUMN_LABELS[metric] for metric in _LATEX_COLUMNS)
        + r" \\",
        r"\hline",
    ]
    for row in aggregates:
        lines.append(
            f"{_latex_escape(row['method'])} & {_latex_escape(row['scope'])} & "
            f"{_latex_escape(row['evidence_status'])} "
            f"& {len(row['seeds'])} & "
            + " & ".join(
                _latex_mean_std(row, metric, 3 if metric != "mean_decision_flops" else 0)
                for metric in _LATEX_COLUMNS
            )
            + r" \\"
        )
    lines.extend([r"\hline", r"\end{tabular}"])
    if not aggregates:
        lines.insert(-2, r"% No evaluation rows were supplied; no results are claimed. \\")
    return "\n".join(lines) + "\n"


def _collect_failures(inputs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    failures: list[dict[str, Any]] = []
    for item in inputs:
        report = item["report"]
        errors = report.get("errors", [])
        if errors:
            if not isinstance(errors, list):
                raise ValueError(f"errors must be a list for input {item['label']}")
            for error in errors:
                failures.append(
                    {
                        "source": item["label"],
                        "method": "audit",
                        "scope": "",
                        "seed": "",
                        "category": "evidence_audit_error",
                        "detail": str(error),
                    }
                )
        blocker = report.get("comparison_blocker")
        if blocker is not None:
            failures.append(
                {
                    "source": item["label"],
                    "method": "audit",
                    "scope": "",
                    "seed": "",
                    "category": "comparison_blocker",
                    "detail": str(blocker),
                }
            )
        if item["role"] not in {"sweep", "evaluation"}:
            continue
        candidates = report.get("runs", [report])
        if not isinstance(candidates, list):
            continue
        for candidate in candidates:
            if not isinstance(candidate, Mapping):
                continue
            row_report = candidate.get("report", report)
            if not isinstance(row_report, Mapping):
                continue
            method = candidate.get("preset", row_report.get("preset", item["label"]))
            seed = _seed_for_row(candidate)
            episodes = row_report.get("episodes")
            if not isinstance(episodes, list):
                episodes = row_report.get("results", [])
            if not isinstance(episodes, list):
                continue
            for index, episode in enumerate(episodes):
                if not isinstance(episode, Mapping) or episode.get("success") is True:
                    continue
                steps = episode.get("steps")
                max_steps = row_report.get("max_steps")
                deadline_limited = episode.get("deadline_limited_plans", 0)
                if (
                    not isinstance(deadline_limited, bool)
                    and isinstance(deadline_limited, (int, float))
                    and deadline_limited > 0
                ):
                    category = "planner_deadline"
                elif (
                    isinstance(steps, (int, float))
                    and isinstance(max_steps, (int, float))
                    and steps >= max_steps
                ):
                    category = "step_limit"
                else:
                    category = "unsuccessful_episode"
                detail = f"episode {index} did not report success"
                if steps is not None:
                    detail += f" after {steps} steps"
                failures.append(
                    {
                        "source": item["label"],
                        "method": str(method),
                        "scope": _scope_for_row(
                            row_report, report, item["label"]
                        ),
                        "seed": str(seed),
                        "category": category,
                        "detail": detail,
                    }
                )
    return failures


def _markdown_escape(value: object) -> str:
    return str(value).replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def _failure_markdown(failures: Sequence[Mapping[str, Any]]) -> str:
    category_counts = Counter(str(failure["category"]) for failure in failures)
    lines = [
        "# Failure analysis",
        "",
        f"Total recorded failures or audit blockers: {len(failures)}.",
        "",
        "| Category | Count |",
        "|---|---:|",
    ]
    for category, count in sorted(category_counts.items()):
        lines.append(f"| {category} | {count} |")
    if not failures:
        lines.extend(["", "No failures were present in the supplied evidence. This does not establish research completeness."])
        return "\n".join(lines) + "\n"
    lines.extend(
        [
            "",
            "## Recorded evidence",
            "",
            "| Source | Method | Scope | Seed | Category | Detail |",
            "|---|---|---|---|---|---|",
        ]
    )
    for failure in failures:
        values = [
            _markdown_escape(failure["source"]),
            _markdown_escape(failure["method"]),
            _markdown_escape(failure["scope"]),
            _markdown_escape(failure["seed"]),
            _markdown_escape(failure["category"]),
            _markdown_escape(failure["detail"]),
        ]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines) + "\n"


def _manuscript(title: str, status_counts: Mapping[str, int]) -> str:
    status_text = ", ".join(
        f"{status}: {count}" for status, count in sorted(status_counts.items())
    ) or "unverified: 0"
    return f"""# {_markdown_escape(title)}

> Evidence status: {status_text}. This file is a scaffold, not a completed scientific manuscript.

## Abstract

The abstract must be written only after the required benchmark, calibration, compute-matched,
ablation, and robustness evidence has passed its predefined gates. No scientific result is
asserted by this compiler.

## Contributions

Variable-step latent prediction and hierarchical latent subgoals are already published, so they
are not claimable here. The claimable contributions are the ones the nearest prior work lacks:

1. Uncertainty-triggered adaptive horizon truncation: the macro-step schedule downshifts while
   cumulative predictive uncertainty stays below `tau_stop`, rather than at a fixed maximum
   horizon (VLWM, arXiv:2606.21775) or at architecturally fixed strides (HWM, arXiv:2604.03208).
2. A dual stopping signal: heteroscedastic β-NLL variance plus nearest-neighbour latent
   manifold drift, evaluated against a cached latent index.
3. A compute-matched evaluation of that mechanism on OGBench and Meta-World over a frozen
   V-JEPA 2.1 backbone, including the horizon-collapse curve that motivates it.

Claims must be narrowed to the evidence that is actually present and reproducible.

## Related work

Cite VLWM and HWM as the nearest variable-step and hierarchical latent-planning prior work, and
The Planning Limits of Latent World Models (arXiv:2609.39235) as the diagnosis that motivates
autonomous horizon selection. Position the contribution as the uncertainty-aware adaptive-horizon
layer rather than variable-step prediction itself; the verified citation table and the reviewer
risks it leaves open are recorded in `docs/related-work.md`.

## Method

Describe the frozen V-JEPA 2.1 representation, β-NLL predictor, inverse-dynamics and cosine
auxiliaries, manifold-drift signal, and adaptive CEM only after their implementations and
checkpoints are linked to evidence.

## Experiments

Populate this section from `ablation-table.md`, confidence intervals, and the final verified
sweep reports. Report negative and below-gate outcomes. Do not promote smoke-only canaries,
synthetic tests, or partial caches to research results.

## Failure analysis

Use `failure-analysis.md` and preserve environment-, seed-, and method-specific failures.

## Limitations and reviewer risks

State these even when the gates pass. The reported plannable-range collapse persists under
perfect state prediction (arXiv:2609.39235), so the mechanism must be defended as keeping
subgoals inside the plannable range rather than as a better dynamics model. An adaptive schedule
has to beat the best tuned fixed schedule at matched compute, not the default one. Uncertainty
discrimination metrics such as AUROC are intermediate; only closed-loop success at matched
simulator steps is a planning result.

## Reproducibility

Use `commands.json` for exact command provenance and `SHA256SUMS` to verify the release bundle.
"""


def _commands_document(
    commands: Sequence[Mapping[str, Any]], generator_argv: Sequence[str]
) -> dict[str, Any]:
    import torch

    return {
        "schema_version": RELEASE_SCHEMA_VERSION,
        "generator_argv": list(generator_argv),
        "runtime": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "torch": torch.__version__,
        },
        "commands": list(commands),
    }


def compile_release(
    manifest_path: str | Path,
    output_dir: str | Path,
    *,
    generator_argv: Sequence[str] | None = None,
) -> dict[str, Any]:
    manifest_path = Path(manifest_path).resolve()
    manifest = _read_json_object(manifest_path)
    if manifest.get("schema_version") != RELEASE_SCHEMA_VERSION:
        raise ValueError(
            f"manifest schema_version must be {RELEASE_SCHEMA_VERSION}"
        )
    title = manifest.get("title", "Uncertainty-Aware Variable-Horizon Latent World Model")
    if not isinstance(title, str) or not title.strip():
        raise ValueError("manifest title must be a non-empty string")
    commands = _normalize_commands(manifest.get("commands"))
    inputs = _load_inputs(manifest, manifest_path)
    output_dir = Path(output_dir).resolve()

    rows = _extract_rows(inputs)
    row_identities: set[tuple[str, str, str]] = set()
    for row in rows:
        identity = (str(row["method"]), str(row["scope"]), str(row["seed"]))
        if identity in row_identities:
            raise ValueError(f"duplicate method/scope/seed evidence row: {identity}")
        row_identities.add(identity)
    aggregates = _aggregate_rows(rows)
    failures = _collect_failures(inputs)
    status_counts = Counter(str(item["evidence_status"]) for item in inputs)
    serializable_rows = [
        {
            "method": row["method"],
            "scope": row["scope"],
            "seed": row["seed"],
            "evidence_status": row["evidence_status"],
            "source": row["source"],
            "summary": row["summary"],
            "confidence_intervals": row["confidence_intervals"],
            "provenance": row["provenance"],
        }
        for row in rows
    ]
    input_records = [
        {key: value for key, value in item.items() if key != "report"} for item in inputs
    ]
    summary = {
        "schema_version": RELEASE_SCHEMA_VERSION,
        "title": title,
        "evidence_status_counts": dict(sorted(status_counts.items())),
        "all_inputs_labeled_research_complete": status_counts.get("research_complete", 0)
        == len(inputs),
        "inputs": input_records,
        "rows": serializable_rows,
        "ablation_rows": aggregates,
        "failures": failures,
        "failure_count": len(failures),
        "outputs": list(RELEASE_OUTPUT_FILES),
    }
    if output_dir.exists():
        if not output_dir.is_dir():
            raise ValueError(f"output path is not a directory: {output_dir}")
        if any(output_dir.iterdir()):
            raise ValueError(f"output directory must be empty: {output_dir}")
    else:
        output_dir.mkdir(parents=True)
    _write_json(output_dir / "release-summary.json", summary)
    (output_dir / "ablation-table.csv").write_text(
        _csv_text(
            ("method", "scope", "evidence_status", "seeds", "n_runs")
            + tuple(
                f"{metric}_{stat}"
                for metric in _TABLE_METRICS
                for stat in ("mean", "std", "n")
            ),
            aggregates,
        ),
        encoding="utf-8",
    )
    (output_dir / "ablation-table.md").write_text(
        _ablation_markdown(aggregates), encoding="utf-8"
    )
    (output_dir / "ablation-table.tex").write_text(
        _ablation_latex(aggregates), encoding="utf-8"
    )
    (output_dir / "failures.csv").write_text(
        _csv_text(("source", "method", "scope", "seed", "category", "detail"), failures),
        encoding="utf-8",
    )
    (output_dir / "failure-analysis.md").write_text(
        _failure_markdown(failures), encoding="utf-8"
    )
    (output_dir / "manuscript.md").write_text(
        _manuscript(title, status_counts), encoding="utf-8"
    )
    _write_json(
        output_dir / "commands.json",
        _commands_document(commands, generator_argv or []),
    )
    checksum_lines = [
        f"{_sha256_file(output_dir / name)}  {name}"
        for name in RELEASE_OUTPUT_FILES
        if name != "SHA256SUMS"
    ]
    (output_dir / "SHA256SUMS").write_text(
        "\n".join(checksum_lines) + "\n", encoding="utf-8"
    )
    return {
        "passed": True,
        "output_dir": str(output_dir),
        "input_count": len(inputs),
        "row_count": len(rows),
        "failure_count": len(failures),
        "evidence_status_counts": dict(sorted(status_counts.items())),
        "all_inputs_labeled_research_complete": summary[
            "all_inputs_labeled_research_complete"
        ],
    }


def verify_release(output_dir: str | Path) -> dict[str, Any]:
    output_dir = Path(output_dir).resolve()
    errors: list[str] = []
    if not output_dir.is_dir():
        return {"passed": False, "errors": [f"release directory does not exist: {output_dir}"]}
    expected_files = set(RELEASE_OUTPUT_FILES)
    actual_entries = {path.name for path in output_dir.iterdir()}
    missing = sorted(expected_files - actual_entries)
    unexpected = sorted(actual_entries - expected_files)
    if missing:
        errors.append(f"missing release files: {', '.join(missing)}")
    if unexpected:
        errors.append(f"unexpected release files: {', '.join(unexpected)}")
    checksum_path = output_dir / "SHA256SUMS"
    if checksum_path.is_file():
        try:
            checksum_lines = checksum_path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeError) as exc:
            errors.append(f"cannot read SHA256SUMS: {exc}")
            checksum_lines = []
        seen: set[str] = set()
        for line in checksum_lines:
            match = re.fullmatch(r"([0-9a-f]{64})  (.+)", line)
            if match is None:
                errors.append(f"malformed checksum line: {line}")
                continue
            expected_hash, name = match.groups()
            if name in seen:
                errors.append(f"duplicate checksum entry: {name}")
            seen.add(name)
            if name not in expected_files - {"SHA256SUMS"}:
                errors.append(f"checksum names an unexpected file: {name}")
                continue
            path = output_dir / name
            if not path.is_file():
                errors.append(f"checksum target is missing: {name}")
            elif _sha256_file(path) != expected_hash:
                errors.append(f"checksum mismatch: {name}")
        omitted = sorted((expected_files - {"SHA256SUMS"}) - seen)
        if omitted:
            errors.append(f"checksum entries missing: {', '.join(omitted)}")
    summary_path = output_dir / "release-summary.json"
    if summary_path.is_file():
        try:
            summary = _read_json_object(summary_path)
        except (OSError, UnicodeError, ValueError, TypeError) as exc:
            errors.append(f"cannot read valid release-summary.json: {exc}")
        else:
            if summary.get("schema_version") != RELEASE_SCHEMA_VERSION:
                errors.append("release-summary schema_version is invalid")
            outputs = summary.get("outputs")
            if outputs != list(RELEASE_OUTPUT_FILES):
                errors.append("release-summary output inventory is invalid")
            status_counts = summary.get("evidence_status_counts")
            if not isinstance(status_counts, dict):
                errors.append("release-summary evidence status inventory is invalid")
            else:
                if any(status not in RELEASE_EVIDENCE_STATUSES for status in status_counts):
                    errors.append("release-summary contains an unsupported evidence status")
                counts_valid = all(
                    not isinstance(count, bool)
                    and isinstance(count, int)
                    and count >= 0
                    for count in status_counts.values()
                )
                if not counts_valid:
                    errors.append("release-summary evidence counts are invalid")
            inputs = summary.get("inputs")
            rows = summary.get("rows")
            ablations = summary.get("ablation_rows")
            failures = summary.get("failures")
            for name, value in (
                ("inputs", inputs),
                ("rows", rows),
                ("ablation_rows", ablations),
                ("failures", failures),
            ):
                if not isinstance(value, list):
                    errors.append(f"release-summary {name} must be a list")
            if isinstance(failures, list) and summary.get("failure_count") != len(failures):
                errors.append("release-summary failure count is inconsistent")
            if isinstance(inputs, list) and isinstance(status_counts, dict) and counts_valid:
                if sum(status_counts.values()) != len(inputs):
                    errors.append("release-summary evidence counts do not match inputs")
                expected_complete = status_counts.get("research_complete", 0) == len(inputs)
                if summary.get("all_inputs_labeled_research_complete") is not expected_complete:
                    errors.append("release-summary research-complete label is inconsistent")
            if isinstance(inputs, list):
                for index, item in enumerate(inputs):
                    if not isinstance(item, dict):
                        errors.append(f"release-summary input {index} is invalid")
                        continue
                    if item.get("evidence_status") not in RELEASE_EVIDENCE_STATUSES:
                        errors.append(f"release-summary input {index} status is invalid")
                    digest = item.get("sha256")
                    if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
                        errors.append(f"release-summary input {index} checksum is invalid")
    return {
        "passed": not errors,
        "verified_file_count": len(expected_files),
        "errors": errors,
        "integrity_only": True,
        "scientific_eligibility": "not_established_by_release_integrity_verification",
    }
