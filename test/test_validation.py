"""Synthetic checks of the cluster validation code (chromatin contribution: chromatin/check_structural.py).

    python test/test_validation.py
"""
from __future__ import annotations

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # greta/

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

import clustering_sensitivity as sensitivity
import evaluation as ev
import plotting
import runs


def close(a, b, tol=0.01):
    assert abs(a - b) <= tol, (a, b)


def sigmoid(u, mid, rate=0.05):
    return 1.0 / (1.0 + np.exp(-(u - mid) / rate))


def test_timing():
    u = np.linspace(0, 1, 201)
    rise, bump, fall = sigmoid(u, 0.5), np.exp(-0.5 * ((u - 0.4) / 0.1) ** 2), 1 - sigmoid(u, 0.7)
    d = ev.TimingDescriptors.from_curve(u, np.column_stack([rise, bump, fall]), ("E", "P", "D"))
    assert (d.direction["E"], d.direction["P"], d.direction["D"]) == (1, 1, -1)
    close(d.u_half["E"], 0.5), close(d.width["E"], 0.22), close(d.return_m["E"], 0)
    close(d.u_half["P"], 0.282), close(d.width["P"], 0.169), close(d.return_m["P"], 1)
    close(d.u_half["D"], 0.7), close(d.return_m["D"], 0)
    row = d.to_dict()
    close(row["lag_D"], 0.2), close(row["lag_P"], -0.218)
    off = ev.TimingDescriptors.from_curve(u, np.column_stack([rise, bump, fall]), ("E", "P", "D"),
                                          (True, False, True))
    assert np.isnan(off.u_half["P"]) and off.order == "E<D"
    assert ev.event_order(dict(E=0.5, P=0.51, D=0.2), ("E", "P", "D")) == "D<E=P"
    assert ev.event_order(dict(E=0.5, P=0.515, D=0.53), ("E", "P", "D")) == "E=P=D"


def timing_fixture():
    rows = []
    for i in range(10):
        lag = -0.1 if i < 8 else 0.1
        rows.append(dict(direction_E=1.0, direction_D=1.0, return_E=0.1, return_D=0.1, u_peak_E=0.8,
                         u_peak_D=0.6, u_half_E=0.5, u_half_D=0.5 + lag, width_E=0.2, width_D=0.2,
                         lag_D=lag, order="D<E" if lag < 0 else "E<D"))
    return pd.DataFrame(rows, index=[f"g{i}" for i in range(10)])


def eval_set(n=10, amp_e=1.0, amp_d=0.5):
    obs = pd.DataFrame(dict(used_E=True, used_D=True, range_z_E=amp_e, range_z_D=amp_d),
                       index=[f"g{i}" for i in range(n)])
    return dict(modalities=["E", "D"], obs=obs)


def test_annotation():
    timing = timing_fixture()
    s = eval_set()
    t = ev.cluster_summary(s, np.ones(10, dtype=int), {1: "g0"}, timing, ev.EvalConfig(n_lag_boot=100),
                           phase_shift=np.linspace(-1, 1, 10)).iloc[0]
    assert t["name"] == "E-dominant up, sustained, D concordant before E"
    close(t["timing_D_share"], 0.8), close(t["top_order_frac"], 0.8), close(t["median_lag_D"], -0.1)
    close(t["amplitude_share_E"], 2 / 3), close(t["share_used_D"], 1.0)
    assert t["lag_D_ci_low"] <= t["median_lag_D"] <= t["lag_D_ci_high"]
    close(t["median_phase_shift"], 0)
    # the two expression-leading genes move ten times more: they now set the weighted summaries
    s_w = eval_set()
    s_w["obs"].loc[["g8", "g9"], ["range_z_E", "range_z_D"]] = 10.0
    t = ev.cluster_summary(s_w, np.ones(10, dtype=int), {1: "g0"}, timing, ev.EvalConfig(n_lag_boot=100)).iloc[0]
    assert t["timing_D"] == "after E" and t["median_lag_D"] == 0.1
    amp = ev.amplitudes(s)
    named = ev.cluster_name(ev.gene_classes(timing.assign(lag_D=[0.0] * 5 + [-0.1] * 5), ["E", "D"], amp))
    assert named["timing_D"] == "mixed"
    no_d = timing[["direction_E", "return_E"]].assign(direction_P=1.0, return_P=0.9, lag_P=-0.1)
    named = ev.cluster_name(ev.gene_classes(no_d, ["E", "P"], np.column_stack([np.ones(10), np.ones(10)])))
    assert named["name"] == "sustained, P concordant before E" and "timing_D" not in named


def test_clear_outputs():
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(f"{d}/figures/ds-tool-L__3d")
        open(f"{d}/figures/ds-tool-L__3d/x.png", "w").close()
        open(f"{d}/ds-tool-L__3d_genes.tsv", "w").close()
        runs.clear_outputs(d, "ds", "tool", {"ds-tool-L"})
        assert os.listdir(f"{d}/figures") == [] and not os.path.exists(f"{d}/ds-tool-L__3d_genes.tsv")


def blobs(seed=0):
    rng = np.random.default_rng(seed)
    centres = np.array([[0, 0], [8, 0], [0, 8], [8, 8]], dtype=float)
    labels = np.repeat(np.arange(1, 5), 30)
    x = centres[labels - 1] + rng.normal(0, 0.15, (labels.size, 2))
    return np.sqrt(((x[:, None] - x[None]) ** 2).sum(-1)), labels


def test_sensitivity():
    D, labels = blobs()
    genes = [f"g{i}" for i in range(len(labels))]
    rows, found = sensitivity.compare_methods(D, genes, labels, "ward", "l2", True)
    by = {r["method"]: r for r in rows}
    assert set(by) == {"complete", "kmedoids", "average", "leiden"}
    assert all(by[m]["status"] == "done" and by[m]["k"] == 4 for m in ("complete", "kmedoids", "average"))
    assert all(by[m]["ari_vs_primary"] > 0.99 for m in by)
    assert set(found) == set(by)
    assert sensitivity.fixed_k_methods("elastic", "average") == ["complete", "kmedoids"]
    assert sensitivity.fixed_k_methods("l2", "kmedoids") == ["complete", "average", "ward"]
    rows, _ = sensitivity.compare_methods(D, genes, labels, "kmedoids", "l2", True)
    assert {r["method"] for r in rows} == {"complete", "average", "ward", "leiden"}


def test_plot():
    table = pd.DataFrame(dict(cluster=[1], mean_jaccard=[0.8], size=[10]))
    fig = plotting.plot_evaluation(0.7, table, plotting.cluster_palette([1]))
    plotting.plt.close(fig)
    fig = plotting.plot_evaluation(np.nan, table, plotting.cluster_palette([1]))
    plotting.plt.close(fig)


def write_pipeline(root):
    import anndata as ad
    import clustering as cl
    import portraits as po
    from lineage import write_config

    dataset, tool, code, sid = "ds", "tool", "ds-tool-L", "ds-tool-L__3d"
    chain = ["domain", "regcurve/fit", "label", "portrait", "l2", "ward"]
    n, u = 80, np.linspace(0.01, 0.99, 30)
    rng = np.random.default_rng(0)
    cls = np.tile([0, 1], n // 2)
    F = np.zeros((n, u.size, 3))
    F[:, :, 0] = sigmoid(u, 0.55)
    F[:, :, 1] = sigmoid(u, 0.5)
    F[:, :, 2] = np.where(cls[:, None] == 0, sigmoid(u, 0.3), 1 - sigmoid(u, 0.3))
    F += rng.normal(0, 0.03, F.shape)
    Z = F - F.mean(axis=1, keepdims=True)
    X, _ = po.scale_to_unit(Z, "rms")
    genes = [f"g{i}" for i in range(n)]
    obs = pd.DataFrame({"has_enhancer_link": True}, index=genes)
    for m in "EPD":
        obs[f"state_{m}"], obs[f"p_{m}"] = "tested", 1e-4
        obs[f"used_{m}"] = True
        obs[f"range_z_{m}"] = Z[:, :, "EPD".index(m)].max(axis=1) - Z[:, :, "EPD".index(m)].min(axis=1)
    a = po.to_anndata(dict(X=X, Z=Z, F=F, obs=obs.copy(), modalities=["E", "P", "D"]), u)
    a.uns.update(lineage="L", dim="3d", modalities=["E", "P", "D"], u_grid=u)
    stage = lambda name, links=chain: runs.stage_dir(root, dataset, name, links)
    for folder, cfg in ((stage("portraits", chain[:4]), dict(normalization=dict(scale="rms"))),
                        (stage("distances", chain[:5]),
                         dict(config=dict(distance="l2"), distance=dict(is_euclidean=True))),
                        (stage("clusters"), dict(config=cl.ClusteringConfig(method="ward", k_min=2,
                                                                           k_max=4).settings()))):
        write_config(folder, **cfg)
    a.write_h5ad(os.path.join(stage("portraits", chain[:4]), f"{sid}.h5ad"))
    os.makedirs(stage("gene_labels", chain[:3]))
    ad.AnnData(obs=obs).write_h5ad(os.path.join(stage("gene_labels", chain[:3]), f"{code}.h5ad"))
    from distances import make_distance
    D = make_distance("l2").matrix(X)
    np.savez(os.path.join(stage("distances", chain[:5]), f"{sid}.npz"), D=D, genes=np.asarray(genes))
    res = cl.PortraitClustering(cl.ClusteringConfig(method="ward", k_min=2, k_max=4), True).fit(D, genes)
    res.anndata().write_h5ad(os.path.join(stage("clusters"), f"{sid}.h5ad"))
    return dataset, tool, sid, chain, n


def test_pipeline_files():
    with tempfile.TemporaryDirectory() as root:
        dataset, tool, sid, chain, n = write_pipeline(root)
        original_chain = runs.resolve_chain
        size = {key: i + 1 for i, key in enumerate(runs.CHAIN)}
        runs.resolve_chain = lambda output, ds, upto, given: (chain + ["eval"])[:size[upto]]
        try:
            found = ev.run(dataset, tool, root, {}, figures=False, n_boot=3, n_lag_boot=50)
            table = pd.read_csv(os.path.join(found["out_dir"], f"{sid}_clusters.tsv"), sep="\t")
            assert {"name", "median_return_D", "median_lag_D", "mean_jaccard"} <= set(table.columns)
            os.rename(found["out_dir"], runs.stage_dir(root, dataset, "evaluation", chain + ["eval"]))
            out = sensitivity.run(dataset, tool, root, {})
            assert len(pd.read_csv(os.path.join(out["out_dir"], "sensitivity.tsv"), sep="\t")) == 4
        finally:
            runs.resolve_chain = original_chain


if __name__ == "__main__":
    tests =[(k, v) for k, v in list(globals().items()) if k.startswith("test_")]
    for name, test in tests:
        test()
        print(f"PASS {name}")
    print(f"{len(tests)} tests passed")
