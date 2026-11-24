import glob, sys, numpy as np, pandas as pd, anndata as ad
pd.set_option('display.width', 250)
R = sys.argv[1] if len(sys.argv) > 1 else '/Users/lrcq/greta-paper/hpc_results/2026-11-20/output/share_seq'   # <output>/share_seq
P = glob.glob(R + '/portraits/*/*/*/*pvgene*/*centremean*')[0]
E = glob.glob(R + '/evaluation/*/*/*/*pvgene*/*centremean*/l2/kmedoids*/*ampw*')[0]
rng = np.random.default_rng(0)

def crossing(u, y, level):
    i = np.flatnonzero(y >= level)
    if not i.size: return np.nan
    i = i[0]
    if i == 0: return u[0]
    return u[i - 1] + (level - y[i - 1]) * (u[i] - u[i - 1]) / (y[i] - y[i - 1])

def progress(u, f):
    d = f - f[0]; i = int(np.argmax(np.abs(d))); return d / d[i] if d[i] != 0 else None, i

def wmed(x, w):
    k = np.isfinite(x) & (w > 0); x, w = x[k], w[k]; o = np.argsort(x); c = np.cumsum(w[o]) / w.sum()
    return x[o][np.searchsorted(c, 0.5)]

def boot(x, w, B=1000):
    n = len(x); s = [wmed(x[i], w[i]) for i in (rng.integers(0, n, n) for _ in range(B))]
    return np.percentile(s, [2.5, 97.5])

rows = []
for lin in ('Hair_Shaft_cuticle.cortex', 'TAC_2', 'Medulla'):
    for t in ('cellrank', 'palantir'):
        sid = f'share_seq-{t}-{lin}__3d'
        a = ad.read_h5ad(f'{P}/{sid}.h5ad'); u = np.asarray(a.uns['u_grid'], float)
        X = np.asarray(a.X, float).reshape(a.n_obs, 3, len(u)).transpose(0, 2, 1)
        g = pd.read_csv(f'{E}/{sid}_genes.tsv', sep='\t', index_col='gene').loc[a.obs_names.astype(str)]
        an = pd.read_csv(f'{E}/{sid}_clusters.tsv', sep='\t').set_index('cluster')
        ok = (g.used_E & g.used_D).to_numpy()
        w = np.minimum(g.range_z_E, g.range_z_D).to_numpy()
        on_E = np.full(len(g), np.nan); on_D = on_E.copy(); half_E = on_E.copy(); half_D = on_E.copy(); prog = on_E.copy()
        yD = [None] * len(g)
        for i in np.flatnonzero(ok):
            ye, ie = progress(u, X[i, :, 0]); yd, idd = progress(u, X[i, :, 2])
            if ye is None or yd is None: continue
            on_E[i] = crossing(u[:ie + 1], ye[:ie + 1], 0.1); on_D[i] = crossing(u[:idd + 1], yd[:idd + 1], 0.1)
            half_E[i] = crossing(u[:ie + 1], ye[:ie + 1], 0.5); half_D[i] = crossing(u[:idd + 1], yd[:idd + 1], 0.5)
            yD[i] = yd
            prog[i] = np.interp(on_E[i], u, yd)          # share of D's change done at E onset
        cl = g.cluster.to_numpy()
        def summarise(mask, label):
            idx = np.flatnonzero(mask & np.isfinite(prog))
            if idx.size < 20: return
            # null: E onset of gene i with D of another gene of the same group
            null = []
            for _ in range(200):
                perm = rng.permutation(idx)
                null.append(wmed(np.array([np.interp(on_E[i], u, yD[j]) for i, j in zip(idx, perm)]), w[idx]))
            pr = wmed(prog[idx], w[idx]); lo, hi = boot(prog[idx], w[idx])
            lag_on = wmed(on_D[idx] - on_E[idx], w[idx]); lag_h = wmed(half_D[idx] - half_E[idx], w[idx])
            rows.append(dict(lineage=lin, tool=t, group=label, n=idx.size,
                             onset_E=wmed(on_E[idx], w[idx]), onset_D=wmed(on_D[idx], w[idx]), onset_lag=lag_on,
                             half_lag=lag_h, D_done_at_E_onset=pr, ci=f'[{lo:.2f}, {hi:.2f}]',
                             null_median=np.median(null), null_95=np.percentile(null, 95),
                             p_vs_null=(1 + np.sum(np.array(null) >= pr)) / (1 + len(null)),
                             share_D_onset_first=np.average((on_D[idx] < on_E[idx] - 0.02), weights=w[idx])))
        summarise(np.ones(len(g), bool), 'ALL genes (lineage)')
        for c, r in an.iterrows():
            summarise(cl == c, f"c{c} {r.dominant_axis}-{r.dominant_direction}")
T = pd.DataFrame(rows); print(T.round(3).to_string(index=False)); T.to_csv('priming.tsv', sep='\t', index=False)
