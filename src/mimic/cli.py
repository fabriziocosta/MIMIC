"""Command-line interface for one-shot MIMIC data generation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ._version import __version__
from .mimic import mimic_data


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    input_path = Path(args.filename)
    if not input_path.exists():
        parser.error(f"input file does not exist: {input_path}")

    output_path = Path(args.output) if args.output is not None else _default_output_path(input_path)
    report_path = Path(args.identifiability_report) if args.identifiability_report else None
    has_distance_filter = args.min_distance_k is not None or args.min_neighbor_distance is not None
    filtered = args.exclude_ancestor_top_k is not None or has_distance_filter
    collect_report = report_path is not None or filtered
    if report_path is not None:
        if report_path.suffix.lower() != ".csv":
            parser.error("--identifiability-report must name a .csv file")
        if report_path.resolve() in {input_path.resolve(), output_path.resolve()}:
            parser.error("--identifiability-report must be separate from the input and generated output")
        if args.save_model and report_path.resolve() == Path(args.save_model).resolve():
            parser.error("--identifiability-report must be separate from the saved model")
        if args.load_model and report_path.resolve() == Path(args.load_model).resolve():
            parser.error("--identifiability-report must be separate from the loaded model")

    columns = _parse_columns(args.columns, parser)
    try:
        df = _read_frame(input_path)
    except ValueError as exc:
        parser.error(str(exc))
    try:
        result = mimic_data(
            df,
            columns=columns,
            mode=args.mode,
            capacity=args.capacity,
            save_model=args.save_model,
            load_model=args.load_model,
            refit=args.refit,
            random_state=args.random_state,
            n_iterations=args.n_iterations,
            include_original=args.include_original,
            return_identifiability=collect_report,
            exclude_ancestor_top_k=args.exclude_ancestor_top_k,
            ancestor_max_retries=args.ancestor_max_retries,
            min_distance_k=args.min_distance_k,
            min_neighbor_distance=args.min_neighbor_distance,
            distance_numeric_weight=args.distance_numeric_weight,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    synthetic, report = result if collect_report else (result, None)
    try:
        _write_frame(synthetic, output_path)
        if report_path is not None:
            _write_frame(report, report_path)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Wrote {len(synthetic)} rows to {output_path}")
    if filtered and not report.empty:
        final = report.iloc[-1]
        print(
            f"Final filter kept {len(synthetic)} of {int(final.n_candidates)} final candidates "
            f"after {int(final.n_retry_rounds)} retry rounds; "
            f"{int(final.n_generated_total)} rows generated across all passes."
        )
    if has_distance_filter and not report.empty:
        print(f"Distance floor: {final.distance_floor:.6g}; closest retained: {final.closest_original_distance_min:.6g}.")
    if report_path is not None:
        print(f"Wrote ancestor-rank report to {report_path}")
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mimic-data",
        description=(
            "Fit MIMIC on a tabular data file and write a synthetic dataset with "
            "the same number of rows. CSV, Parquet, and Excel are supported."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("filename", help="Input .csv, .parquet, .xls, or .xlsx file.")
    parser.add_argument(
        "-o",
        "--output",
        help="Output filename. Defaults to '<input_stem>_mimic<input_suffix>' in the same directory.",
    )
    parser.add_argument(
        "--columns",
        default="auto",
        help=(
            "Column role specification. Use 'auto' for heuristic inference, or pass a JSON mapping "
            "such as '{\"ignore\":[\"id\"],\"regression\":[\"age\"],\"classification\":[\"segment\"]}'. "
            "Prefix with @ to read the JSON mapping from a file."
        ),
    )
    parser.add_argument(
        "--mode",
        default="factorised",
        choices=["identity", "direct", "factorised", "joint", "0", "1", "2", "3"],
        help="MIMIC preset mode. Defaults to %(default)s.",
    )
    parser.add_argument(
        "--capacity",
        type=float,
        default=0.25,
        help="Model capacity in [0, 1]. Defaults to %(default)s.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=None,
        help="Optional random seed for reproducible generation.",
    )
    parser.add_argument(
        "--save-model",
        default=None,
        help="Optional path where the fitted MIMIC model should be saved.",
    )
    parser.add_argument(
        "--load-model",
        default=None,
        help="Optional path to a fitted MIMIC model to load before sampling.",
    )
    parser.add_argument(
        "--refit",
        action="store_true",
        help="Fit a fresh model even when --load-model is supplied.",
    )
    parser.add_argument(
        "--n-iterations",
        type=int,
        default=1,
        help="Generate this many batches in sequence, returning only the last. Defaults to %(default)s.",
    )
    parser.add_argument(
        "--include-original",
        action="store_true",
        help="Mix the original training rows with the preceding synthetic batch each round.",
    )
    parser.add_argument(
        "--identifiability-report",
        metavar="REPORT.csv",
        help="Write mean ancestor rank and nearest-ancestor percentage per iteration.",
    )
    parser.add_argument(
        "--exclude-ancestor-top-k",
        type=int,
        metavar="K",
        help="Discard final rows whose anchor is among the K nearest original rows. Default: off.",
    )
    parser.add_argument(
        "--ancestor-max-retries",
        type=int,
        default=32,
        metavar="N",
        help="Maximum additional draws to refill a filtered final batch (default: %(default)s).",
    )
    distance = parser.add_mutually_exclusive_group()
    distance.add_argument(
        "--min-distance-k", type=int, metavar="K",
        help="Minimum distance to any original, calibrated to the mean kth-other-original distance.",
    )
    distance.add_argument(
        "--min-neighbor-distance", type=float, metavar="DISTANCE",
        help="Use this positive absolute distance floor instead of calibrating it from K.",
    )
    parser.add_argument(
        "--distance-numeric-weight", type=float, default=0.5,
        help="Numeric share of mixed distance when both feature types are present (default: %(default)s).",
    )
    return parser


def _parse_columns(value: str, parser: argparse.ArgumentParser):
    if value in {"auto", "None", "none"}:
        return "auto" if value == "auto" else None
    try:
        if value.startswith("@"):
            text = Path(value[1:]).read_text()
        else:
            text = value
        parsed = json.loads(text)
    except OSError as exc:
        parser.error(f"could not read columns file {value!r}: {exc}")
    except json.JSONDecodeError as exc:
        parser.error(f"--columns must be 'auto' or valid JSON: {exc}")
    if not isinstance(parsed, dict):
        parser.error("--columns JSON must be an object mapping roles to column lists")
    return parsed


def _read_frame(path: Path):
    suffix = path.suffix.lower()
    if suffix == ".csv":
        import pandas as pd

        return pd.read_csv(path)
    if suffix == ".parquet":
        import pandas as pd

        return pd.read_parquet(path)
    if suffix in {".xls", ".xlsx"}:
        import pandas as pd

        return pd.read_excel(path)
    raise ValueError(f"Unsupported input format {suffix!r}; expected .csv, .parquet, .xls, or .xlsx")


def _write_frame(df, path: Path) -> None:
    suffix = path.suffix.lower()
    path.parent.mkdir(parents=True, exist_ok=True)
    if suffix == ".csv":
        df.to_csv(path, index=False)
        return
    if suffix == ".parquet":
        df.to_parquet(path, index=False)
        return
    if suffix in {".xls", ".xlsx"}:
        df.to_excel(path, index=False)
        return
    raise ValueError(f"Unsupported output format {suffix!r}; expected .csv, .parquet, .xls, or .xlsx")


def _default_output_path(path: Path) -> Path:
    return path.with_name(f"{path.stem}_mimic{path.suffix}")


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
