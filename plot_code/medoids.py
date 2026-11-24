"""Medoid views (plotting.plot_medoid_views) for the cluster runs already on disk.

For every set of a cluster run folder (<output>/<dataset>/clusters/<...>/<distance>/<cluster run>/)
it reads the cluster labels and medoids (<set>.h5ad) and the matching portraits, and saves
medoid_views.png/.pdf in the evaluation figure folder of that set
(<output>/<dataset>/evaluation/<...>/<cluster run>/<eval run>/figures/<set>/), or next to the
cluster files with --out when there is no evaluation run.

    python plot_code/medoids.py <cluster run folder> [--out <folder>]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import sys

GRETA = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path = [p for p in sys.path if os.path.abspath(p or ".") != os.path.dirname(os.path.abspath(__file__))]
sys.path.insert(0, GRETA)                       # greta's plotting, not this folder's scripts

import anndata as ad  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import plotting  # noqa: E402


def load_portraits(path: str) -> dict:
    """Same layout as portraits.load_set: X (G, P, M), genes, modalities, uns."""
    a = ad.read_h5ad(path)
    u = np.asarray(a.uns["u_grid"], dtype=np.float64)
    mods = list(a.uns["modalities"])
    G, P, M = a.n_obs, len(u), len(mods)
    X = np.asarray(a.X, dtype=np.float64).reshape(G, M, P).transpose(0, 2, 1)
    return dict(X=X, genes=pd.Index(a.obs_names).astype(str), modalities=mods, uns=dict(a.uns))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="cluster run folder (contains <set>.h5ad and config.json)")
    ap.add_argument("--out", default=None, help="write all figures here instead of the evaluation folders")
    args = ap.parse_args(argv)

    cdir = os.path.abspath(args.folder.rstrip(os.sep))
    with open(os.path.join(cdir, "config.json")) as fh:
        cfg = json.load(fh)
    up = cfg["upstream"]
    parts = cdir.split(os.sep)
    root = os.sep.join(parts[:parts.index("clusters")])                     # <output>/<dataset>
    por_dir = os.path.join(root, "portraits", up["domain_run"], up["fit_run"], up["label_run"],
                           up["portrait_run"])
    eval_dirs = sorted(glob.glob(os.path.join(cdir.replace(f"{os.sep}clusters{os.sep}",
                                                           f"{os.sep}evaluation{os.sep}"), "*", "")))
    method = cfg["config"]["method"]
    for f in sorted(glob.glob(os.path.join(cdir, "*.h5ad"))):
        sid = os.path.basename(f)[:-len(".h5ad")]
        obs = ad.read_h5ad(f).obs
        s = load_portraits(os.path.join(por_dir, f"{sid}.h5ad"))
        labels = obs["cluster"].reindex(s["genes"]).to_numpy()
        if np.isnan(labels.astype(float)).any():
            raise ValueError(f"{sid}: portrait genes missing from the cluster file")
        labels = labels.astype(int)
        medoids = {int(c): g for g, c in obs.loc[obs["is_medoid"].astype(bool), "cluster"].items()}
        pal = plotting.cluster_palette(sorted(np.unique(labels)))
        title = f"{s['uns'].get('lineage', '')} {s['uns'].get('dim', '')} ({s['uns'].get('tool', '')}, {method})"
        fig = plotting.plot_medoid_views(s["X"], s["genes"], labels, medoids, pal,
                                         modalities=tuple(s["modalities"]),
                                         title=f"{title}: cluster medoids (normalized portraits)")
        targets = [os.path.join(args.out, sid)] if args.out else \
            [os.path.join(e, "figures", sid) for e in eval_dirs] or [os.path.join(cdir, "figures", sid)]
        plotting.save(fig, os.path.join(targets[0], "medoid_views"))
        for t in targets[1:]:
            os.makedirs(t, exist_ok=True)
            for ext in ("png", "pdf"):
                shutil.copy(os.path.join(targets[0], f"medoid_views.{ext}"), t)
        for t in targets:
            print("saved", os.path.join(t, "medoid_views.png"))


if __name__ == "__main__":
    main()
