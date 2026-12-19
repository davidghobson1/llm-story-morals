"""Topic-model the GPT story morals with Toponymy and build an interactive DataMapPlot.

This follows the setup behind the FBslop website topic map: all-MiniLM-L6-v2
embeddings, a 2D UMAP (random_state=42), ToponymyClusterer(min_clusters=4),
Claude topic naming through Toponymy's AnthropicNamer, and the same
create_interactive_plot styling (dark mode, Playfair Display SC, search, topic tree).

Each step saves to --out-dir and loads from there on the next run, so you only pay
for the LLM naming once. Delete the cached files to recompute a step.

Usage (in the `toponymy` conda env):
    export ANTHROPIC_API_KEY=...        # only needed for the naming step
    python moral_topic_map.py [-col moral] [--out-dir ../viz/moral_topic_map]

Without ANTHROPIC_API_KEY, the script stops after clustering and prints the layer sizes.

--dedup clusters each distinct moral once instead of once per tale (case, spacing and a
trailing full stop are ignored), then maps the topics back to every tale. This helps the
short moral+ / moral- phrases, where e.g. "Deception" is the moral of 104 tales: without
it those repeats sit on one point and dominate the clustering. On the map, each distinct
moral is one point, sized by how many tales share it, and its hover lists those tales.
Output goes to a separate <column>_dedup folder, and the smallest cluster size defaults
to 5 instead of 10 because the distinct morals are spread more thinly.
"""

import argparse
import html
import os
import pickle
import sys
import warnings

import numpy as np
import pandas as pd

# Import the numba-based libraries before sentence_transformers/torch: loaded the other
# way round, their OpenMP runtimes clash and ToponymyClusterer.fit segfaults on macOS.
import datamapplot
import umap
from toponymy import Toponymy, ToponymyClusterer
from toponymy.llm_wrappers import AnthropicNamer
from sentence_transformers import SentenceTransformer

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "..", "data", "application")


def load_data(col):
    morals = pd.read_csv(os.path.join(DATA_DIR, "gpt_responses_fairytalez.csv"))
    meta = pd.read_csv(os.path.join(DATA_DIR, "fairytalez_dataset.csv"))
    df = morals.drop(columns=["orig_text", "text"]).merge(
        meta[["orig_index", "title", "nation", "continent", "region", "source"]],
        on="orig_index",
        how="left",
        validate="one_to_one",
    )
    df = df[df[col].notna()].reset_index(drop=True)
    df[col] = df[col].astype(str).str.strip()
    return df


def normalise(s):
    return s.str.strip().str.lower().str.rstrip(".").str.replace(r"\s+", " ", regex=True)


def nation_label(nation):
    return nation.replace("_", " ").title()


def hover_moral(moral, col):
    """First line of the hover: the moral, or for moral+/- e.g. "<u>Honesty</u> is good behaviour"."""
    suffix = {"moral+": " is good behaviour", "moral-": " is bad behaviour"}.get(col)
    return f"<u>{html.escape(moral)}</u>{suffix}" if suffix else html.escape(moral)


def pull_in_islands(X, link_frac=0.04, margin_frac=0.12, min_gap_frac=0.06):
    """Move detached islands of points closer to the main blob, for display only.

    UMAP puts tight stacks of identical short morals (e.g. 44 x "Honesty") far from
    everything else, which shrinks the rest of the map. Points closer than link_frac of
    the map's width are joined into islands; the largest island is the main blob. Each
    other island beyond the main blob's edge is shifted, without changing its shape,
    straight towards the blob's centre until it sits margin_frac of the blob's radius
    outside the edge, further out if it would land on an island already placed.
    """
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    X = np.asarray(X, dtype=float).copy()
    tree = cKDTree(X)
    _, comp = connected_components(tree.sparse_distance_matrix(tree, np.ptp(X, axis=0).max() * link_frac))
    sizes = np.bincount(comp)
    main = comp == sizes.argmax()
    centre = np.median(X[main], axis=0)
    radius = np.quantile(np.linalg.norm(X[main] - centre, axis=1), 0.98)
    target = radius * (1 + margin_frac)
    min_gap = radius * min_gap_frac

    placed = [X[main]]
    islands = [c for c in np.argsort(-sizes) if c != sizes.argmax()]
    for c in islands:
        m = comp == c
        offset = X[m].mean(axis=0) - centre
        dist = np.linalg.norm(offset)
        if dist <= target:
            placed.append(X[m])
            continue
        direction = offset / dist
        pts = X[m] - offset                       # island centred on the blob's centre
        step = target
        while True:
            moved = pts + direction * step
            others = np.vstack(placed)
            if cKDTree(others).query(moved)[0].min() >= min_gap or step >= dist:
                break
            step += min_gap
        X[m] = moved
        placed.append(moved)
    return X


def build_points(df, col, dedup, max_tales_in_hover=5):
    """One row per point on the map: a tale, or with dedup a distinct moral and its tales."""
    tale_html = ('<div>- ' + df["title"].map(html.escape) + '</div>'
                 '<div style="color:#aaa">' + df["nation"].map(nation_label).map(html.escape) + '</div>')
    tale_search = df["title"] + " " + df["nation"].map(nation_label)
    if not dedup:
        return pd.DataFrame({
            "moral": df[col], "n_tales": 1, "tales_html": tale_html,
            "search": df[col] + " " + tale_search, "url": df["source"].fillna(""),
            "continent": df["continent"].fillna("Unknown"),
        }), np.arange(len(df))

    key = normalise(df[col])
    work = df.assign(_key=key, _tale_html=tale_html, _tale_search=tale_search)
    rows = []
    for k, g in work.groupby("_key", sort=False):
        shown = "".join(g["_tale_html"].head(max_tales_in_hover))
        extra = len(g) - max_tales_in_hover
        if extra > 0:
            shown += f'<div style="color:#aaa">… and {extra} more tales</div>'
        continents = g["continent"].dropna().unique()
        rows.append({
            "_key": k,
            "moral": g[col].mode().iloc[0],      # most common spelling of this moral
            "n_tales": len(g),
            "tales_html": shown,
            "search": g[col].iloc[0] + " " + " ".join(g["_tale_search"]),
            "url": g["source"].fillna("").iloc[0],
            "continent": continents[0] if len(continents) == 1 else "Several continents",
        })
    points = pd.DataFrame(rows)
    point_of_tale = key.map(pd.Series(np.arange(len(points)), index=points["_key"])).to_numpy()
    return points.drop(columns="_key"), point_of_tale


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-col", default="moral", choices=["moral", "moral+", "moral-"],
                        help="which moral column to model (default: moral)")
    parser.add_argument("--out-dir", default=os.path.join(HERE, "..", "viz", "moral_topic_map"))
    parser.add_argument("--embedding-model", default="all-MiniLM-L6-v2")
    parser.add_argument("--llm-model", default=None,
                        help="Claude model for naming (default: Toponymy's AnthropicNamer default)")
    parser.add_argument("--min-clusters", type=int, default=4)
    parser.add_argument("--base-min-cluster-size", type=int, default=None,
                        help="smallest cluster size (default: 10, or 5 with --dedup)")
    parser.add_argument("--point-scale", type=float, default=1.75,
                        help="point size relative to datamapplot's automatic size (default: 1.75)")
    parser.add_argument("--dedup", action="store_true",
                        help="cluster each distinct moral once (see above)")
    args = parser.parse_args()

    tag = {"moral": "moral", "moral+": "moral_pos", "moral-": "moral_neg"}[args.col]
    # how each column is described to the topic-naming LLM, and the plot titles
    describe = {
        "moral": ("story morals", "one-sentence moral",
                  "Story Morals", "A data map of the morals of {n:,} folktales"),
        "moral+": ("positive story morals", "short phrase naming the value or virtue the story promotes",
                   "Positive Morals", "A data map of the values promoted by {n:,} folktales"),
        "moral-": ("negative story morals", "short phrase naming the behaviour or vice the story warns against",
                   "Negative Morals", "A data map of the vices warned against in {n:,} folktales"),
    }
    object_desc, moral_form, plot_title, plot_subtitle = describe[args.col]
    if args.base_min_cluster_size is None:
        # distinct morals are sparser than one-per-tale points, so allow smaller clusters
        args.base_min_cluster_size = 5 if args.dedup else 10
    out = os.path.join(args.out_dir, tag + ("_dedup" if args.dedup else ""))
    os.makedirs(out, exist_ok=True)

    df = load_data(args.col)
    points, point_of_tale = build_points(df, args.col, args.dedup)
    text = points["moral"].tolist()
    print(f"{len(df):,} morals from column '{args.col}'"
          + (f", {len(text):,} distinct" if args.dedup else ""))

    # 1) embeddings
    embedding_model = SentenceTransformer(args.embedding_model)
    emb_path = os.path.join(out, "embeddings.npy")
    if os.path.exists(emb_path):
        embeddings = np.load(emb_path)
    else:
        embeddings = embedding_model.encode(text, show_progress_bar=True)
        np.save(emb_path, embeddings)
    assert len(embeddings) == len(text), "cached embeddings don't match the data; delete the cache"

    # 2) UMAP to 2D
    map_path = os.path.join(out, "embeddings_2d.npy")
    if os.path.exists(map_path):
        embeddings_2d = np.load(map_path)
    else:
        embeddings_2d = umap.UMAP(n_components=2, random_state=42).fit_transform(embeddings)
        np.save(map_path, embeddings_2d)

    # 3) hierarchical clustering
    clusterer_path = os.path.join(out, "clusterer.pkl")
    if os.path.exists(clusterer_path):
        with open(clusterer_path, "rb") as f:
            clusterer = pickle.load(f)
    else:
        clusterer = ToponymyClusterer(min_clusters=args.min_clusters,
                                      base_min_cluster_size=args.base_min_cluster_size,
                                      verbose=True)
        clusterer.fit(clusterable_vectors=embeddings_2d, embedding_vectors=embeddings)
        with open(clusterer_path, "wb") as f:
            pickle.dump(clusterer, f)
    for i, layer in enumerate(clusterer.cluster_layers_):
        labels = np.asarray(layer.cluster_labels)
        print(f"  layer {i}: {len(np.unique(labels[labels >= 0]))} clusters, "
              f"{(labels < 0).mean():.0%} unclustered")

    # 4) LLM topic naming (paid API calls, about one per cluster)
    names_path = os.path.join(out, "topic_names.pkl")
    if os.path.exists(names_path):
        with open(names_path, "rb") as f:
            topic_name_vectors = pickle.load(f)
    else:
        key = os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            sys.exit("ANTHROPIC_API_KEY is not set: stopping before topic naming.")
        llm = AnthropicNamer(api_key=key, **({"model": args.llm_model} if args.llm_model else {}))
        llm.test_llm_connectivity()
        topic_model = Toponymy(
            llm_wrapper=llm,
            text_embedding_model=embedding_model,
            clusterer=clusterer,
            object_description=object_desc,
            corpus_description=(
                (f"the {len(text):,} distinct " if args.dedup else "")
                + f"{object_desc} of {len(df):,} folktales and fairy tales from "
                f"{df['nation'].nunique()} ethnicities, each summarised by an LLM as a {moral_form}"),
            exemplar_delimiters=["<EXAMPLE_MORAL>\n", "\n</EXAMPLE_MORAL>\n\n"],
        )
        topic_model.fit(text, embeddings, embeddings_2d)
        topic_name_vectors = [layer.topic_name_vector for layer in topic_model.cluster_layers_]
        with open(names_path, "wb") as f:
            pickle.dump(topic_name_vectors, f)

    # save topic assignments for further analysis
    # (one row per tale, also with --dedup)
    assignments = df[["orig_index", "title", "nation", "continent", args.col]].copy()
    for i, names in enumerate(topic_name_vectors):
        assignments[f"topic_layer{i}"] = np.asarray(names)[point_of_tale]
    assignments.to_csv(os.path.join(out, "morals_with_topics.csv"), index=False)

    # 5) interactive plot, styled like the FBslop website map
    # with --dedup, a point's size grows with the number of tales sharing its moral
    size_kwds = {"marker_size_array": np.sqrt(points["n_tales"].to_numpy())} if args.dedup else {}
    # for display only (the clustering above used the original layout): the short
    # moral+/- phrases leave far-off islands of repeated phrases, so bring them closer
    display_2d = pull_in_islands(embeddings_2d) if args.col != "moral" else embeddings_2d
    plot = datamapplot.create_interactive_plot(
        display_2d,
        *topic_name_vectors,
        hover_text=points["search"].tolist(),   # what the search box matches
        extra_point_data=pd.DataFrame({
            "url": points["url"].values,
            "moral": points["moral"].map(lambda m: hover_moral(m, args.col)).values,
            "tales_html": points["tales_html"].values,
        }),
        hover_text_html_template="""
            <div>{moral}</div>
            <br>
            {tales_html}
        """,
        on_click="window.open(`{url}`)",
        colormap_rawdata=[points["continent"].values],
        colormap_metadata=[{"field": "continent", "description": "Continent", "cmap": "tab10"}],
        font_family="Playfair Display SC",
        title=plot_title,
        sub_title=plot_subtitle.format(n=len(df)),
        enable_search=True,
        search_field="hover_text",
        darkmode=True,
        enable_topic_tree=True,
        topic_tree_kwds={"color_bullets": True},
        **size_kwds,
    )
    html_path = os.path.join(out, "interactive_morals.html")
    plot.save(html_path)

    with open(html_path) as f:
        page = f.read()
    # datamapplot hard-codes "Clusters" as the name of the default colouring in the
    # colour menu; call it "Topic" instead.
    old = '{"field": "none", "description": "Clusters"'
    assert page.count(old) == 1, "datamapplot's colormap menu changed; update the Topic rename"
    page = page.replace(old, '{"field": "none", "description": "Topic"')
    # Scale every point's radius by --point-scale. deck.gl's radiusScale multiplies the size
    # datamapplot works out, so this works for fixed and per-point sizes alike.
    old = 'radiusUnits:"common",lineWidthUnits:"common"'
    assert page.count(old) == 1, "datamapplot's point layer changed; update the point scaling"
    page = page.replace(old, f'radiusScale:{args.point_scale},' + old)
    # When the map is embedded in another page (e.g. the website, which has its own intro),
    # hide its title and subtitle; opened on its own, it keeps them. A narrow embed (e.g. two
    # maps side by side) also hides the topic tree, which would cover most of the map, but
    # keeps the colour menu (Topic / Continent) and its legend, which datamapplot hides at
    # 768px wide or less.
    old = "<head>"
    assert page.count(old) == 1 and page.count('id="title-container"') == 1 \
        and page.count('id="topic-tree"') == 1, \
        "datamapplot's page layout changed; update the embedded-map rules"
    page = page.replace(old, old + """
<script>if (window.self !== window.top) document.documentElement.classList.add("embedded");</script>
<style>
  .embedded #title-container { display: none; }
  @media (max-width: 900px) { .embedded #topic-tree { display: none; } }
  @media (max-width: 768px) { .embedded .stack.bottom-left, .embedded .stack.top-right { display: flex; } }
</style>""")
    with open(html_path, "w") as f:
        f.write(page)
    print(f"saved {html_path}")


if __name__ == "__main__":
    main()
