"""Download the cross-encoder reranker once and store it in the project folder.

After running this script the application loads the reranker from
``./ms-marco-MiniLM-L-6-v2`` with ``local_files_only=True`` and never needs
network access again (100% offline operation).

Usage:
    python download_rerank.py            # download (or copy from the HF cache) if missing
    python download_rerank.py --force    # overwrite the local copy
"""

from __future__ import annotations

import argparse
import os
import sys

os.environ.setdefault("USE_TF", "0")

from src import config  # noqa: E402
from src.reranker import local_model_available, predict_logits, sigmoid  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="overwrite an existing local copy")
    args = parser.parse_args()

    target = config.RERANK_MODEL_LOCAL_DIR
    if local_model_available(target) and not args.force:
        print(f"Reranker already available locally: {target}")
    else:
        from sentence_transformers import CrossEncoder

        print(f"Downloading {config.RERANK_MODEL_HF_ID} ...")
        model = CrossEncoder(config.RERANK_MODEL_HF_ID)
        target.mkdir(parents=True, exist_ok=True)
        model.save(str(target))
        print(f"Saved to {target}")

    # Sanity check: reload strictly offline and score a relevant / irrelevant pair.
    from sentence_transformers import CrossEncoder

    reloaded = CrossEncoder(str(target), local_files_only=True)
    question = "Which database does the BackOffice use?"
    logits = predict_logits(
        reloaded,
        question,
        ["The BackOffice stores its metadata in an Oracle database.", "The weather in Lisbon is sunny."],
    )
    relevant, irrelevant = (sigmoid(x) for x in logits)
    print(f"Offline load OK. Relevance: related={relevant:.3f}, unrelated={irrelevant:.3f}")
    if relevant <= irrelevant:
        print("Unexpected scores: the model may be corrupted. Re-run with --force.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
