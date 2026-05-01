"""
Train both models in sequence.

Run
---
    python scripts/train_all.py [--skip-gnn]

Flags
-----
    --skip-gnn   Skip GNN training (useful when PyG is not installed).
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train DDI prediction models.")
    parser.add_argument("--skip-gnn", action="store_true",
                        help="Skip GNN training (e.g. if PyG is not installed).")
    args = parser.parse_args()

    # ── Random Forest ─────────────────────────────────────────────────────────
    logger.info("=" * 55)
    logger.info("  Step 1/2 – Training Random Forest")
    logger.info("=" * 55)
    from training.train_rf import train_rf
    train_rf()
    logger.info("RF training complete.\n")

    # ── GNN ───────────────────────────────────────────────────────────────────
    if args.skip_gnn:
        logger.info("GNN training skipped (--skip-gnn flag).")
    else:
        logger.info("=" * 55)
        logger.info("  Step 2/2 – Training GNN (GraphSAGE)")
        logger.info("=" * 55)
        try:
            from training.train_gnn import train_gnn
            train_gnn()
            logger.info("GNN training complete.\n")
        except SystemExit:
            logger.warning("GNN training aborted (torch_geometric not installed).")

    logger.info("=" * 55)
    logger.info("  All done!  Start the API with:")
    logger.info("  uvicorn api.main:app --reload --port 8000")
    logger.info("=" * 55)


if __name__ == "__main__":
    main()
