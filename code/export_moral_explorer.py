"""Export each tale and its three GPT morals as JSON, for the website's moral explorer.

The explorer (on the Story Morals page of the website) lets visitors pick a continent,
a culture and a tale, or search by title, and shows the tale's full-sentence moral and
its positive and negative morals.

Usage:
    python export_moral_explorer.py [--out ../viz/moral_explorer/tales.json]

Then copy the JSON to the website's static/visuals/story-morals/tales.json.
"""

import argparse
import json
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "..", "data", "application")

# Display names for culture labels that title-casing alone doesn't fix.
CULTURE_NAMES = {
    "cataloanian": "Catalan",      # typo in the source data
    "zimbabwe": "Zimbabwean",      # the only country name among the adjectives
}


def culture_name(nation):
    return CULTURE_NAMES.get(nation, nation.replace("_", " ").title())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=os.path.join(HERE, "..", "viz", "moral_explorer", "tales.json"))
    args = parser.parse_args()

    morals = pd.read_csv(os.path.join(DATA_DIR, "gpt_responses_fairytalez.csv"))
    meta = pd.read_csv(os.path.join(DATA_DIR, "fairytalez_dataset.csv"))
    df = morals[["orig_index", "moral", "moral+", "moral-"]].merge(
        meta[["orig_index", "title", "nation", "continent", "source"]],
        on="orig_index", how="left", validate="one_to_one",
    )

    def text(v):
        return None if pd.isna(v) else str(v).strip()

    tales = [
        {
            "id": int(r.orig_index),
            "title": text(r.title),
            "culture": culture_name(r.nation),
            "continent": text(r.continent),
            "url": text(r.source),
            "moral": text(r.moral),
            "positive": text(r._3),   # moral+
            "negative": text(r._4),   # moral- (missing for 130 tales)
        }
        for r in df.itertuples()
    ]
    tales.sort(key=lambda t: (t["continent"], t["culture"], t["title"].lower()))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(tales, f, ensure_ascii=False, separators=(",", ":"))
    print(f"wrote {len(tales):,} tales to {args.out}")


if __name__ == "__main__":
    main()
