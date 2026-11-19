
#!/usr/bin/env python3
"""
Compare Lite-Pi0.5 experiment results.

Supported inputs:
    benchmark_summary.csv
    evaluation_summary.csv

Outputs:
    experiment_comparison.csv
    experiment_comparison.md
    experiment_comparison.tex
    pareto_frontier.csv
    comparison_report.json

Features:
    - Merge architecture benchmark and offline evaluation
    - Compare layers and visual token counts
    - Compute latency speedup relative to baseline
    - Compute GPU memory reduction
    - Compute parameter reduction
    - Compute action error changes
    - Identify latency-memory Pareto frontier
    - Generate Markdown and LaTeX tables

Important:
    Action MSE is an offline prediction metric.
    It is not robot task success rate.

    A missing metric is represented as NaN.
    Missing values are never replaced with zero.

    Only experiments with comparable evaluation settings
    should be compared quantitatively.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd


@dataclass
class ComparisonConfig:
    benchmark_root: str
    evaluation_root: Optional[str]
    output_dir: str

    baseline_layers: int
    baseline_visual_tokens: int

    latency_column: str
    memory_column: str

    require_evaluation: bool
    strict_settings: bool


BENCHMARK_COLUMNS = {
    "experiment_id",
    "layers",
    "visual_tokens",
    "flow_steps",
    "initialization_sec",
    "total_parameters",
    "trainable_parameters",
    "context_tokens_mean",
    "latency_mean_sec",
    "latency_p50_sec",
    "latency_p95_sec",
    "encoding_mean_sec",
    "kv_projection_mean_sec",
    "ode_mean_sec",
    "peak_allocated_mb_mean",
    "peak_allocated_mb_max",
    "peak_reserved_mb_mean",
    "peak_reserved_mb_max",
}


EVALUATION_COLUMNS = {
    "experiment_id",
    "layers",
    "visual_tokens",
    "flow_steps",
    "batch_size",
    "num_batches",
    "num_samples",
    "flow_loss_mean",
    "action_mse_mean",
    "action_mae_mean",
    "action_rmse_mean",
    "observation_to_action_sec_mean",
    "peak_allocated_mb_mean",
}


def find_csv_files(
    root: str | Path,
    filename: str,
) -> list[Path]:
    """
    Recursively locate summary CSV files.
    """
    root = Path(root)

    if not root.exists():
        raise FileNotFoundError(
            f"Input directory does not exist: {root}"
        )

    files = sorted(
        root.rglob(filename)
    )

    if not files:
        raise FileNotFoundError(
            f"No {filename} files found under {root}"
        )

    return files


def read_summary_files(
    paths: list[Path],
    required_columns: set[str],
    source_name: str,
) -> pd.DataFrame:
    """
    Read and concatenate experiment summary files.

    Each source file contributes its path for provenance.
    """
    frames = []

    for path in paths:
        frame = pd.read_csv(path)

        missing = required_columns - set(
            frame.columns
        )

        if missing:
            raise ValueError(
                f"{path} is missing columns: "
                f"{sorted(missing)}"
            )

        frame["source_file"] = str(
            path.resolve()
        )

        frame["source_type"] = source_name

        frames.append(frame)

    return pd.concat(
        frames,
        ignore_index=True,
    )


def normalize_numeric_columns(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    """
    Convert known numeric columns safely.

    Non-numeric values become NaN rather than
    silently becoming zero.
    """
    result = frame.copy()

    numeric_columns = [
        column
        for column in result.columns
        if (
            column not in {
                "experiment_id",
                "source_file",
                "source_type",
            }
            and not column.endswith("_path")
        )
    ]

    for column in numeric_columns:
        result[column] = pd.to_numeric(
            result[column],
            errors="coerce",
        )

    return result


def validate_unique_variants(
    frame: pd.DataFrame,
    source_name: str,
) -> None:
    """
    Require one summary row per architecture variant.

    This prevents accidentally mixing different training
    seeds, checkpoints, flow steps, or datasets.

    If multiple independent runs exist, aggregate them
    separately with explicit experiment metadata.
    """
    keys = [
        "layers",
        "visual_tokens",
    ]

    duplicates = frame.duplicated(
        subset=keys,
        keep=False,
    )

    if duplicates.any():
        rows = frame.loc[
            duplicates,
            keys + ["experiment_id"],
        ]

        raise ValueError(
            f"Duplicate {source_name} variants found.\n"
            f"{rows.to_string(index=False)}\n"
            "Use one summary per architecture or "
            "aggregate repeated runs explicitly."
        )


def validate_settings(
    frame: pd.DataFrame,
    strict: bool,
    source_name: str,
) -> None:
    """
    Check comparable benchmark settings.
    """
    if not strict:
        return

    for column in (
        "flow_steps",
        "batch_size",
    ):
        if column not in frame.columns:
            continue

        values = frame[column].dropna().unique()

        if len(values) > 1:
            raise ValueError(
                f"{source_name} mixes different "
                f"{column} values: {values.tolist()}"
            )


def prepare_benchmark(
    root: str,
    strict_settings: bool,
) -> pd.DataFrame:
    paths = find_csv_files(
        root,
        "benchmark_summary.csv",
    )

    frame = read_summary_files(
        paths,
        BENCHMARK_COLUMNS,
        "benchmark",
    )

    frame = normalize_numeric_columns(
        frame
    )

    validate_unique_variants(
        frame,
        "benchmark",
    )

    validate_settings(
        frame,
        strict_settings,
        "benchmark",
    )

    rename = {
        "experiment_id": "benchmark_experiment_id",
        "source_file": "benchmark_source_file",
        "flow_steps": "benchmark_flow_steps",
        "batch_size": "benchmark_batch_size",
    }

    return frame.rename(
        columns=rename
    )


def prepare_evaluation(
    root: str,
    strict_settings: bool,
) -> pd.DataFrame:
    paths = find_csv_files(
        root,
        "evaluation_summary.csv",
    )

    frame = read_summary_files(
        paths,
        EVALUATION_COLUMNS,
        "evaluation",
    )

    frame = normalize_numeric_columns(
        frame
    )

    validate_unique_variants(
        frame,
        "evaluation",
    )

    validate_settings(
        frame,
        strict_settings,
        "evaluation",
    )

    rename = {
        "experiment_id": "evaluation_experiment_id",
        "source_file": "evaluation_source_file",
        "flow_steps": "evaluation_flow_steps",
        "batch_size": "evaluation_batch_size",
        "peak_allocated_mb_mean": (
            "evaluation_peak_allocated_mb_mean"
        ),
    }

    return frame.rename(
        columns=rename
    )


def merge_results(
    benchmark: pd.DataFrame,
    evaluation: Optional[pd.DataFrame],
    require_evaluation: bool,
) -> pd.DataFrame:
    """
    Merge on architecture keys.

    Benchmark rows remain the primary reference.
    """
    if evaluation is None:
        if require_evaluation:
            raise ValueError(
                "Evaluation results were required "
                "but no evaluation directory was provided."
            )

        return benchmark.copy()

    how = (
        "inner"
        if require_evaluation
        else "left"
    )

    merged = benchmark.merge(
        evaluation,
        on=["layers", "visual_tokens"],
        how=how,
        validate="one_to_one",
        suffixes=("", "_evaluation"),
    )

    if merged.empty:
        raise RuntimeError(
            "No matching architecture variants "
            "between benchmark and evaluation."
        )

    return merged


def safe_ratio(
    numerator: pd.Series,
    denominator: float,
) -> pd.Series:
    if (
        not math.isfinite(denominator)
        or denominator == 0.0
    ):
        return pd.Series(
            np.nan,
            index=numerator.index,
        )

    return numerator / denominator


def add_relative_metrics(
    frame: pd.DataFrame,
    config: ComparisonConfig,
) -> pd.DataFrame:
    """
    Add relative metrics using one architecture baseline.

    Definitions:
        speedup = baseline_latency / variant_latency

        latency_reduction_pct =
            100 * (1 - variant_latency / baseline_latency)

        memory_reduction_pct =
            100 * (1 - variant_memory / baseline_memory)

        parameter_reduction_pct =
            100 * (1 - variant_params / baseline_params)

        action_mse_change_pct =
            100 * (variant_mse / baseline_mse - 1)

    Positive speedup > 1 means faster.
    Positive reduction means smaller.
    Positive action MSE change means worse error.
    """
    result = frame.copy()

    baseline_rows = result[
        (result["layers"] == config.baseline_layers)
        & (
            result["visual_tokens"]
            == config.baseline_visual_tokens
        )
    ]

    if len(baseline_rows) != 1:
        raise ValueError(
            "Exactly one baseline row is required. "
            f"Requested layers={config.baseline_layers}, "
            f"tokens={config.baseline_visual_tokens}; "
            f"found {len(baseline_rows)}."
        )

    baseline = baseline_rows.iloc[0]

    latency_column = config.latency_column
    memory_column = config.memory_column

    for column in (
        latency_column,
        memory_column,
        "total_parameters",
    ):
        if column not in result.columns:
            raise KeyError(
                f"Missing comparison metric: {column}"
            )

    baseline_latency = float(
        baseline[latency_column]
    )

    baseline_memory = float(
        baseline[memory_column]
    )

    baseline_parameters = float(
        baseline["total_parameters"]
    )

    variant_latency = pd.to_numeric(
        result[latency_column],
        errors="coerce",
    )

    variant_memory = pd.to_numeric(
        result[memory_column],
        errors="coerce",
    )

    variant_parameters = pd.to_numeric(
        result["total_parameters"],
        errors="coerce",
    )

    result["speedup_x"] = safe_ratio(
        pd.Series(
            baseline_latency,
            index=result.index,
        ),
        1.0,
    ) / variant_latency.replace(0.0, np.nan)

    result["latency_reduction_pct"] = (
        100.0
        * (
            1.0
            - safe_ratio(
                variant_latency,
                baseline_latency,
            )
        )
    )

    result["memory_reduction_pct"] = (
        100.0
        * (
            1.0
            - safe_ratio(
                variant_memory,
                baseline_memory,
            )
        )
    )

    result["parameter_reduction_pct"] = (
        100.0
        * (
            1.0
            - safe_ratio(
                variant_parameters,
                baseline_parameters,
            )
        )
    )

    if "action_mse_mean" in result.columns:
        baseline_mse = float(
            baseline["action_mse_mean"]
        )

        variant_mse = pd.to_numeric(
            result["action_mse_mean"],
            errors="coerce",
        )

        result["action_mse_change_pct"] = (
            100.0
            * (
                safe_ratio(
                    variant_mse,
                    baseline_mse,
                )
                - 1.0
            )
        )

    else:
        result["action_mse_change_pct"] = np.nan

    return result


def calculate_pareto_frontier(
    frame: pd.DataFrame,
    latency_column: str,
    memory_column: str,
) -> pd.DataFrame:
    """
    Identify nondominated architectures.

    A variant is dominated if another variant has:
        latency <= its latency
        memory <= its memory

    with at least one strict improvement.

    Only latency and memory are considered.
    Action quality is not part of this frontier.
    """
    valid = frame.dropna(
        subset=[
            latency_column,
            memory_column,
        ]
    ).copy()

    valid = valid[
        np.isfinite(
            valid[latency_column]
        )
        & np.isfinite(
            valid[memory_column]
        )
    ]

    if valid.empty:
        return valid

    values = valid[
        [
            latency_column,
            memory_column,
        ]
    ].to_numpy(dtype=np.float64)

    dominated = np.zeros(
        len(values),
        dtype=bool,
    )

    for i in range(len(values)):
        for j in range(len(values)):
            if i == j:
                continue

            no_worse = np.all(
                values[j] <= values[i]
            )

            strictly_better = np.any(
                values[j] < values[i]
            )

            if no_worse and strictly_better:
                dominated[i] = True
                break

    frontier = valid.loc[
        ~dominated
    ].copy()

    return frontier.sort_values(
        [latency_column, memory_column],
        ascending=True,
    )


def format_number(
    value: Any,
    digits: int = 3,
) -> str:
    if pd.isna(value):
        return "N/A"

    return f"{float(value):.{digits}f}"


def format_integer(
    value: Any,
) -> str:
    if pd.isna(value):
        return "N/A"

    return f"{int(value):,}"


def build_paper_table(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    """
    Create a concise architecture comparison table.
    """
    result = frame.sort_values(
        ["layers", "visual_tokens"],
        ascending=[False, False],
    )

    rows = []

    for _, item in result.iterrows():
        rows.append(
            {
                "Layers": int(item["layers"]),
                "Visual Tokens": int(
                    item["visual_tokens"]
                ),
                "Parameters": format_integer(
                    item["total_parameters"]
                ),
                "Latency (ms)": format_number(
                    item["latency_mean_sec"] * 1000.0,
                    2,
                ),
                "P95 Latency (ms)": format_number(
                    item["latency_p95_sec"] * 1000.0,
                    2,
                ),
                "Peak VRAM (MB)": format_number(
                    item["peak_allocated_mb_max"],
                    1,
                ),
                "Speedup": (
                    format_number(
                        item["speedup_x"],
                        2,
                    ) + "x"
                ),
                "Memory Reduction (%)": format_number(
                    item["memory_reduction_pct"],
                    2,
                ),
                "Action MSE": format_number(
                    item.get(
                        "action_mse_mean",
                        np.nan,
                    ),
                    5,
                ),
                "Flow Loss": format_number(
                    item.get(
                        "flow_loss_mean",
                        np.nan,
                    ),
                    5,
                ),
            }
        )

    return pd.DataFrame(rows)


def dataframe_to_markdown(
    frame: pd.DataFrame,
) -> str:
    """
    Build Markdown without requiring tabulate.
    """
    columns = list(frame.columns)

    header = (
        "| "
        + " | ".join(columns)
        + " |"
    )

    separator = (
        "| "
        + " | ".join(
            ["---"] * len(columns)
        )
        + " |"
    )

    lines = [header, separator]

    for _, row in frame.iterrows():
        values = [
            str(row[column]).replace("|", "\\|")
            for column in columns
        ]

        lines.append(
            "| "
            + " | ".join(values)
            + " |"
        )

    return "\n".join(lines) + "\n"


def latex_escape(value: Any) -> str:
    text = str(value)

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

    return "".join(
        replacements.get(character, character)
        for character in text
    )


def dataframe_to_latex(
    frame: pd.DataFrame,
    caption: str,
    label: str,
) -> str:
    """
    Generate a standalone LaTeX tabular environment.
    """
    columns = list(frame.columns)

    alignment = (
        "l" + "r" * (len(columns) - 1)
    )

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\begin{tabular}{" + alignment + "}",
        r"\hline",
        " & ".join(
            latex_escape(column)
            for column in columns
        ) + r" \\",
        r"\hline",
    ]

    for _, row in frame.iterrows():
        lines.append(
            " & ".join(
                latex_escape(row[column])
                for column in columns
            ) + r" \\"
        )

    lines.extend(
        [
            r"\hline",
            r"\end{tabular}",
            r"\caption{" + latex_escape(caption) + "}",
            r"\label{" + label + "}",
            r"\end{table*}",
        ]
    )

    return "\n".join(lines) + "\n"


def summarize_results(
    frame: pd.DataFrame,
    config: ComparisonConfig,
) -> dict[str, Any]:
    """
    Create a machine-readable comparison summary.
    """
    valid_latency = frame.dropna(
        subset=[config.latency_column]
    )

    valid_memory = frame.dropna(
        subset=[config.memory_column]
    )

    summary: dict[str, Any] = {
        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "baseline": {
            "layers": config.baseline_layers,
            "visual_tokens": (
                config.baseline_visual_tokens
            ),
        },
        "number_of_variants": len(frame),
        "metrics": {
            "latency": config.latency_column,
            "memory": config.memory_column,
        },
    }

    if not valid_latency.empty:
        fastest = valid_latency.loc[
            valid_latency[
                config.latency_column
            ].idxmin()
        ]

        summary["fastest_variant"] = {
            "layers": int(fastest["layers"]),
            "visual_tokens": int(
                fastest["visual_tokens"]
            ),
            "latency_sec": float(
                fastest[config.latency_column]
            ),
        }

    if not valid_memory.empty:
        smallest = valid_memory.loc[
            valid_memory[
                config.memory_column
            ].idxmin()
        ]

        summary["lowest_memory_variant"] = {
            "layers": int(smallest["layers"]),
            "visual_tokens": int(
                smallest["visual_tokens"]
            ),
            "memory_mb": float(
                smallest[config.memory_column]
            ),
        }

    if (
        "action_mse_mean" in frame.columns
        and frame["action_mse_mean"].notna().any()
    ):
        best_error = frame.loc[
            frame["action_mse_mean"].idxmin()
        ]

        summary["lowest_action_mse_variant"] = {
            "layers": int(best_error["layers"]),
            "visual_tokens": int(
                best_error["visual_tokens"]
            ),
            "action_mse": float(
                best_error["action_mse_mean"]
            ),
        }

    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compare Lite-Pi0.5 benchmark and "
            "evaluation results."
        )
    )

    parser.add_argument(
        "--benchmark-root",
        type=str,
        required=True,
    )

    parser.add_argument(
        "--evaluation-root",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default="results/comparison",
    )

    parser.add_argument(
        "--baseline-layers",
        type=int,
        default=32,
    )

    parser.add_argument(
        "--baseline-visual-tokens",
        type=int,
        default=256,
    )

    parser.add_argument(
        "--latency-column",
        type=str,
        default="latency_mean_sec",
    )

    parser.add_argument(
        "--memory-column",
        type=str,
        default="peak_allocated_mb_max",
    )

    parser.add_argument(
        "--require-evaluation",
        action="store_true",
    )

    parser.add_argument(
        "--no-strict-settings",
        action="store_true",
    )

    return parser


def main() -> None:
    args = build_parser().parse_args()

    config = ComparisonConfig(
        benchmark_root=args.benchmark_root,
        evaluation_root=args.evaluation_root,
        output_dir=args.output_dir,
        baseline_layers=args.baseline_layers,
        baseline_visual_tokens=(
            args.baseline_visual_tokens
        ),
        latency_column=args.latency_column,
        memory_column=args.memory_column,
        require_evaluation=args.require_evaluation,
        strict_settings=not args.no_strict_settings,
    )

    output_dir = Path(config.output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    benchmark = prepare_benchmark(
        root=config.benchmark_root,
        strict_settings=config.strict_settings,
    )

    evaluation = None

    if config.evaluation_root is not None:
        evaluation = prepare_evaluation(
            root=config.evaluation_root,
            strict_settings=config.strict_settings,
        )

    merged = merge_results(
        benchmark=benchmark,
        evaluation=evaluation,
        require_evaluation=config.require_evaluation,
    )

    # Ensure flow step settings agree across sources.
    if (
        config.strict_settings
        and "evaluation_flow_steps" in merged.columns
        and "benchmark_flow_steps" in merged.columns
    ):
        both_present = (
            merged["evaluation_flow_steps"].notna()
            & merged["benchmark_flow_steps"].notna()
        )

        mismatch = (
            merged.loc[
                both_present,
                "evaluation_flow_steps",
            ].to_numpy()
            != merged.loc[
                both_present,
                "benchmark_flow_steps",
            ].to_numpy()
        )

        if mismatch.any():
            raise ValueError(
                "Benchmark and evaluation flow_steps "
                "do not match for all variants."
            )

    comparison = add_relative_metrics(
        frame=merged,
        config=config,
    )

    comparison = comparison.sort_values(
        ["layers", "visual_tokens"],
        ascending=[False, False],
    )

    comparison_csv = (
        output_dir / "experiment_comparison.csv"
    )

    comparison.to_csv(
        comparison_csv,
        index=False,
    )

    frontier = calculate_pareto_frontier(
        frame=comparison,
        latency_column=config.latency_column,
        memory_column=config.memory_column,
    )

    frontier_csv = (
        output_dir / "pareto_frontier.csv"
    )

    frontier.to_csv(
        frontier_csv,
        index=False,
    )

    paper_table = build_paper_table(
        comparison
    )

    markdown = dataframe_to_markdown(
        paper_table
    )

    markdown_path = (
        output_dir / "experiment_comparison.md"
    )

    markdown_path.write_text(
        "# Lite-Pi0.5 Architecture Comparison\n\n"
        + markdown
        + "\n"
        + (
            "Note: Action MSE is an offline metric, "
            "not task success rate.\n"
        ),
        encoding="utf-8",
    )

    latex = dataframe_to_latex(
        paper_table,
        caption=(
            "Comparison of Lite-Pi0.5 model "
            "architectures across transformer "
            "depth and visual token count."
        ),
        label="tab:lite_pi05_comparison",
    )

    latex_path = (
        output_dir / "experiment_comparison.tex"
    )

    latex_path.write_text(
        latex,
        encoding="utf-8",
    )

    report = summarize_results(
        frame=comparison,
        config=config,
    )

    report["pareto_frontier"] = [
        {
            "layers": int(row["layers"]),
            "visual_tokens": int(
                row["visual_tokens"]
            ),
            "latency_sec": float(
                row[config.latency_column]
            ),
            "memory_mb": float(
                row[config.memory_column]
            ),
        }
        for _, row in frontier.iterrows()
    ]

    report["config"] = asdict(config)

    report_path = (
        output_dir / "comparison_report.json"
    )

    report_path.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("\nLite-Pi0.5 experiment comparison")
    print(
        paper_table.to_string(
            index=False
        )
    )

    print(
        "\nPareto-optimal architectures:"
    )

    if frontier.empty:
        print(
            "No valid latency/memory measurements."
        )
    else:
        print(
            frontier[
                [
                    "layers",
                    "visual_tokens",
                    config.latency_column,
                    config.memory_column,
                ]
            ].to_string(index=False)
        )

    print(
        f"\nResults saved to: {output_dir.resolve()}"
    )


if __name__ == "__main__":
    main()
