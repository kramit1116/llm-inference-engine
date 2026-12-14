"""Write an evaluation text file for perplexity: WikiText-2 test if reachable, else this repo's own docs.

The source actually used is written next to the text (and into the results), never hidden.
    python scripts/get_eval_text.py --out eval_text.txt
"""

from __future__ import annotations

import argparse
import io
import urllib.request
from pathlib import Path

WIKITEXT_URL = "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/test-00000-of-00001.parquet"


def wikitext2_test() -> str:
    import pandas as pd

    raw = urllib.request.urlopen(WIKITEXT_URL, timeout=60).read()  # noqa: S310 - fixed https host
    df = pd.read_parquet(io.BytesIO(raw))
    return "".join(df["text"].tolist())


def repo_docs() -> str:
    root = Path(__file__).parent.parent
    return "\n\n".join(p.read_text() for p in sorted((root / "docs").glob("*.md")))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="eval_text.txt")
    a = ap.parse_args()
    try:
        text, source = wikitext2_test(), "wikitext-2-raw-v1 test split (Salesforce/wikitext)"
    except Exception as exc:  # network blocked, pandas missing, ...
        text, source = (
            repo_docs(),
            f"this repository's docs/*.md (WikiText-2 unavailable: {type(exc).__name__})",
        )
    Path(a.out).write_text(text, encoding="utf-8")
    Path(a.out + ".source").write_text(source + "\n")
    print(source, len(text), "characters")


if __name__ == "__main__":
    main()
