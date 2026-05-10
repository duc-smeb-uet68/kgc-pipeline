"""CLI entry point for the SocraticKG pipeline.

Runs the full pipeline on a local Excel dataset:
    1. 5W1H-guided QA generation + triple extraction
    2. Entity and relation canonicalization

Example:
    python run.py --dataset-path data/Data-Sub.xlsx --text-field Document
    python run.py --dataset-path data/Data-Sub.xlsx --steps extract
    python run.py --steps canonicalize --output-dir outputs/my_run
"""

import argparse
from pathlib import Path

import pandas as pd

from . import config
from .extraction import run_extraction
from .canonicalization import run_canonicalization


def load_local_dataset(dataset_path: Path, text_field: str) -> list[dict]:
    df = pd.read_excel(dataset_path)
    if text_field not in df.columns:
        available = ", ".join(map(str, df.columns))
        raise ValueError(
            f"Column '{text_field}' not found in {dataset_path}. Available columns: {available}"
        )

    rows = df[df[text_field].notna()].to_dict(orient="records")
    if not rows:
        raise ValueError(
            f"No non-empty rows found in column '{text_field}' of {dataset_path}."
        )
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the SocraticKG knowledge graph construction pipeline.",
    )
    parser.add_argument(
        "--dataset-path",
        type=Path,
        default=Path("data/Data-Sub.xlsx"),
        help="Path to the local Excel dataset (default: data/Data-Sub.xlsx).",
    )
    parser.add_argument(
        "--text-field",
        type=str,
        default="Document",
        help="Name of the column containing the document text (default: Document).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=config.DEFAULT_OUTPUT_DIR,
        help=f"Base output directory (default: {config.DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--steps",
        type=str,
        nargs="+",
        choices=["extract", "canonicalize", "all"],
        default=["all"],
        help="Which pipeline steps to run (default: all).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dirs = config.build_output_dirs(args.output_dir)

    run_all = "all" in args.steps
    do_extract = run_all or "extract" in args.steps
    do_canon = run_all or "canonicalize" in args.steps

    if do_extract:
        print(f"Loading dataset: {args.dataset_path}")
        dataset = load_local_dataset(args.dataset_path, args.text_field)
        run_extraction(
            dataset=dataset,
            qa_dir=dirs["qa"],
            raw_triple_dir=dirs["raw_triples"],
            usage_dir=dirs["usage"],
            text_field=args.text_field,
        )

    if do_canon:
        run_canonicalization(
            raw_triple_dir=dirs["raw_triples"],
            final_triple_dir=dirs["final_triples"],
        )

    print(f"Done. Outputs at: {args.output_dir}")


if __name__ == "__main__":
    main()
