"""Rebuild the external DepMap 24Q4 relation from its original gene-effect CSV."""

from __future__ import annotations

import argparse
from pathlib import Path

from rico.priors.depmap import build_depmap_relation


def main() -> None:
    """Read original source paths and retain the relation and its source record."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=20)
    args = parser.parse_args()
    build_depmap_relation(
        args.source,
        args.catalog,
        args.out / "depmap_relation.npz",
        args.out / "depmap_metadata.json",
        top_k=args.top_k,
    )


if __name__ == "__main__":
    main()
