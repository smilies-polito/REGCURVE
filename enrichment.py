"""
S9 -- GO enrichment of one cluster run (reads only its gene_sets/ folder).

    python enrichment.py --dataset share_seq --tool palantir             # BP, local GO files
    python enrichment.py --dataset share_seq --tool palantir --download  # fetch GO files first

Two backgrounds per set (one lineage, one dimension):
    set level       clustered genes      vs  genes with a tested axis in the lineage (universe)
                                             "what is dynamic along the lineage?"
    cluster level   each cluster         vs  clustered genes of the set
                                             "what distinguishes this regulatory strategy?"

Statistics, fixed in advance: one-sided over-representation (hypergeometric) on counts
propagated up the GO hierarchy (goatools); NOT-qualified and ND annotations removed; terms
with 10-500 annotated background genes; Benjamini-Hochberg within each study set and ontology
over the terms passing the size filter. Population = background genes annotated in the ontology.

GO resources are offline and versioned: go-basic.obo + the MGI GAF (decompressed; goatools
cannot read .gz), in greta/resources/go/<YYYY-MM-DD>/. Release information and checksums are
written in the run's config.json.

Outputs: <output>/<dataset>/enrichment/<...>/<cluster run>/<enrichment run>/
    <set>_set.tsv, <set>_clusters.tsv, <set>_unmapped.tsv, figures/<set>_clusters.*,
    summary.tsv, config.json
"""
from __future__ import annotations

import argparse
import contextlib
import datetime
import gzip
import hashlib
import io
import json
import os
import shutil
import sys
import urllib.request
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.stats import hypergeom

import runs
import utils
from lineage import fmt, write_config
from lineage_fit import write_table

HERE = os.path.dirname(os.path.abspath(__file__))
GO_ROOT = os.path.join(HERE, "resources", "go")
OBO_URL = "https://current.geneontology.org/ontology/go-basic.obo"
GAF_URL = "https://current.geneontology.org/annotations/mgi.gaf.gz"
NAMESPACES = {"BP": "biological_process", "MF": "molecular_function", "CC": "cellular_component"}


@dataclass
class EnrichmentConfig:
    ontologies: tuple = ("BP",)
    min_term_size: int = 10
    max_term_size: int = 500
    alpha: float = 0.05
    exclude_iea: bool = False
    top_terms_plot: int = 5


def _sha256(path, block=2 ** 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


def _header_value(path, key) -> str:
    """First header line starting with `key` (obo 'data-version:', GAF '!date-generated:')."""
    with open(path, encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f):
            if line.startswith(key):
                return line.split(":", 1)[1].strip()
            if i > 50:
                break
    return ""


# ================================================================ resources
class GOResources:
    """GO DAG + filtered mouse annotations, keyed by MGI id, with a symbol/synonym index."""

    def __init__(self, folder, dag, ns2assoc, symbol_to_id, synonym_to_ids, id_to_symbol, exclude_iea):
        self.folder = folder
        self.dag = dag
        self.ns2assoc = ns2assoc              # "BP" -> {MGI id: set(GO ids)}
        self.symbol_to_id = symbol_to_id
        self.synonym_to_ids = synonym_to_ids
        self.id_to_symbol = id_to_symbol
        self.exclude_iea = exclude_iea

    @property
    def obo(self) -> str:
        return os.path.join(self.folder, "go-basic.obo")

    @property
    def gaf(self) -> str:
        return os.path.join(self.folder, "mgi.gaf")

    @staticmethod
    def download(root=GO_ROOT) -> str:
        """Fetch go-basic.obo and mgi.gaf.gz into root/<YYYY-MM-DD>/ and decompress the GAF."""
        folder = os.path.join(root, f"{datetime.date.today():%Y-%m-%d}")
        os.makedirs(folder, exist_ok=True)
        obo = os.path.join(folder, "go-basic.obo")
        gz = os.path.join(folder, "mgi.gaf.gz")
        for url, path in ((OBO_URL, obo), (GAF_URL, gz)):
            print(f"downloading {url}")
            req = urllib.request.Request(url, headers={"User-Agent": "GRETA/enrichment (+goatools)"})
            with urllib.request.urlopen(req, timeout=120) as r, open(path, "wb") as f:
                shutil.copyfileobj(r, f)
        with gzip.open(gz, "rb") as src, open(os.path.join(folder, "mgi.gaf"), "wb") as dst:
            shutil.copyfileobj(src, dst)
        os.remove(gz)
        return folder

    @staticmethod
    def find(root=GO_ROOT) -> str:
        """Newest dated folder under root holding go-basic.obo and mgi.gaf."""
        ok = []
        if os.path.isdir(root):
            for d in sorted(os.listdir(root)):
                f = os.path.join(root, d)
                if os.path.isfile(os.path.join(f, "go-basic.obo")) and os.path.isfile(os.path.join(f, "mgi.gaf")):
                    ok.append(f)
        if not ok:
            raise FileNotFoundError(
                f"no GO resources under {root}: expected {root}/<YYYY-MM-DD>/go-basic.obo and mgi.gaf "
                f"(decompressed). Run with --download on a machine with internet, or fetch "
                f"{OBO_URL} and {GAF_URL} (gunzip it) and copy them there.")
        return ok[-1]

    @classmethod
    def load(cls, folder=None, root=GO_ROOT, exclude_iea=False, log=None) -> "GOResources":
        from goatools.anno.gaf_reader import GafReader
        from goatools.obo_parser import GODag
        folder = folder or cls.find(root)
        out = log if log is not None else io.StringIO()
        with contextlib.redirect_stdout(out):
            dag = GODag(os.path.join(folder, "go-basic.obo"), prt=None, load_obsolete=False)
            rows = GafReader(os.path.join(folder, "mgi.gaf"), prt=None).associations
        ns2assoc = {ns: {} for ns in NAMESPACES}
        symbol_to_id, synonyms, id_to_symbol = {}, {}, {}
        for r in rows:
            symbol_to_id.setdefault(r.DB_Symbol, r.DB_ID)
            id_to_symbol.setdefault(r.DB_ID, r.DB_Symbol)
            for syn in r.DB_Synonym or ():
                synonyms.setdefault(syn, set()).add(r.DB_ID)
            if "NOT" in (r.Qualifier or ()):
                continue
            if r.Evidence_Code == "ND" or (exclude_iea and r.Evidence_Code == "IEA"):
                continue
            if r.GO_ID not in dag or r.NS not in ns2assoc:
                continue
            ns2assoc[r.NS].setdefault(r.DB_ID, set()).add(dag[r.GO_ID].id)   # alt ids -> main id
        return cls(folder, dag, ns2assoc, symbol_to_id, synonyms, id_to_symbol, exclude_iea)

    def map_genes(self, genes) -> tuple[dict, list]:
        """symbol -> MGI id by official symbol, then by a synonym carried by exactly one gene."""
        mapping, unmapped = {}, []
        for g in genes:
            if g in self.symbol_to_id:
                mapping[g] = self.symbol_to_id[g]
            elif len(self.synonym_to_ids.get(g, ())) == 1:
                mapping[g] = next(iter(self.synonym_to_ids[g]))
            else:
                unmapped.append(g)
        return mapping, unmapped

    def info(self) -> dict:
        return dict(folder=self.folder,
                    obo_data_version=_header_value(self.obo, "data-version"),
                    gaf_date_generated=_header_value(self.gaf, "!date-generated"),
                    obo_sha256=_sha256(self.obo), gaf_sha256=_sha256(self.gaf),
                    exclude_iea=self.exclude_iea, removed=["NOT qualifier", "ND evidence"]
                    + (["IEA evidence"] if self.exclude_iea else []))


# =============================================================== enrichment
class GOEnrichment:
    """One over-representation analysis of a study set against a background, per ontology."""

    COLUMNS = ["study", "ontology", "go_id", "name", "depth", "study_count", "study_size",
               "pop_count", "pop_size", "fold", "p", "q", "genes"]

    def __init__(self, resources: GOResources, config: EnrichmentConfig | None = None, log=None):
        self.res = resources
        self.cfg = config or EnrichmentConfig()
        self.log = log

    def run(self, study, background, label: str) -> tuple[pd.DataFrame, dict]:
        """Returns the tested terms (study_count >= 1) and counts for the summary."""
        from goatools.goea.go_enrichment_ns import GOEnrichmentStudyNS
        study, background = list(dict.fromkeys(study)), list(dict.fromkeys(background))
        missing = set(study) - set(background)
        if missing:
            raise ValueError(f"{label}: {len(missing)} study genes are not in the background, "
                             f"e.g. {sorted(missing)[:5]}")
        bg_map, _ = self.res.map_genes(background)
        st_ids = {bg_map[g] for g in study if g in bg_map}
        frames, counts = [], dict(study_size=len(study), study_mapped=len(st_ids),
                                  background_size=len(background), background_mapped=len(bg_map),
                                  terms_tested=0, terms_significant=0)
        for ont in self.cfg.ontologies:
            assoc_all = self.res.ns2assoc[ont]
            pop = sorted({i for i in bg_map.values() if i in assoc_all})     # annotated in this ontology
            st = sorted(set(pop) & st_ids)
            if not st or not pop:
                continue
            assoc = {i: assoc_all[i] for i in pop}
            out = self.log if self.log is not None else io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                goea = GOEnrichmentStudyNS(pop, {ont: assoc}, self.res.dag, propagate_counts=True,
                                           alpha=self.cfg.alpha, methods=["bonferroni"], log=None)
                recs = goea.run_study(st, prt=None)
            rows = []
            for r in recs:
                k, n = r.ratio_in_study
                K, N = r.ratio_in_pop
                if not (self.cfg.min_term_size <= K <= self.cfg.max_term_size):
                    continue                               # size filter BEFORE correction
                p = float(hypergeom.sf(k - 1, N, K, n)) if k > 0 else 1.0     # one-sided
                rows.append(dict(study=label, ontology=ont, go_id=r.GO, name=r.name, depth=r.depth,
                                 study_count=k, study_size=n, pop_count=K, pop_size=N,
                                 fold=(k / n) / (K / N) if n and K else np.nan, p=p,
                                 genes=",".join(sorted(self.res.id_to_symbol.get(i, i)
                                                       for i in r.study_items))))
            if not rows:
                continue
            df = pd.DataFrame(rows)
            df["q"] = utils.bh(df["p"].to_numpy())
            counts["terms_tested"] += len(df)
            counts["terms_significant"] += int((df.q < self.cfg.alpha).sum())
            frames.append(df[df.study_count > 0])
        table = (pd.concat(frames, ignore_index=True)[self.COLUMNS].sort_values(["ontology", "q", "p"])
                 if frames else pd.DataFrame(columns=self.COLUMNS))
        sig = table[table.q < self.cfg.alpha]
        counts["top_term"] = sig.iloc[0]["name"] if len(sig) else ""
        counts["top_q"] = float(sig.iloc[0]["q"]) if len(sig) else np.nan
        return table.reset_index(drop=True), counts


# ================================================================ run folder
def read_gmt(path) -> dict:
    sets = {}
    with open(path) as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                sets[parts[0]] = dict(description=parts[1], genes=[g for g in parts[2:] if g])
    return sets




# ================================================================ run folder
SUMMARY_COLUMNS = ["code", "set", "dataset", "tool", "analysis", "study", "medoid", "study_size",
                   "study_mapped", "background_size", "background_mapped", "terms_tested",
                   "terms_significant", "top_term", "top_q"]


def run_name(c: EnrichmentConfig) -> str:
    """e.g. BP_terms10-500_alpha0.05_ieakept."""
    return (f"{'-'.join(c.ontologies)}_terms{c.min_term_size}-{c.max_term_size}"
            f"_alpha{fmt(float(c.alpha))}_iea{'excluded' if c.exclude_iea else 'kept'}")


class SetEnrichment:
    """Both backgrounds for every set of a cluster run."""

    def __init__(self, gene_dir, out_dir, resources: GOResources, config: EnrichmentConfig | None = None):
        self.gene_dir, self.out = gene_dir, out_dir
        self.res = resources
        self.cfg = config or EnrichmentConfig()

    def run(self, dataset: str, tool: str, codes=None) -> pd.DataFrame:
        import plotting
        os.makedirs(os.path.join(self.out, "figures"), exist_ok=True)
        log = open(os.path.join(self.out, "goatools.log"), "a")
        enr = GOEnrichment(self.res, self.cfg, log=log)
        summary = []
        for gmt in runs.set_files(self.gene_dir, dataset, tool, codes, suffix=".gmt"):
            sid = os.path.basename(gmt)[:-len(".gmt")]
            code, _ = runs.split_set(sid)
            sets = read_gmt(gmt)
            universe = [l.strip() for l in open(os.path.join(self.gene_dir, f"{sid}_universe.txt"))
                        if l.strip()]
            clustered = list(dict.fromkeys(g for s in sets.values() for g in s["genes"]))
            unmapped = []
            for name, genes in (("universe", universe), ("clustered", clustered)):
                _, un = self.res.map_genes(genes)
                unmapped += [dict(set=name, gene=g) for g in un]
            pd.DataFrame(unmapped, columns=["set", "gene"]).to_csv(
                os.path.join(self.out, f"{sid}_unmapped.tsv"), sep="\t", index=False)
            base = dict(code=code, set=sid, dataset=dataset, tool=tool)
            set_tab, c = enr.run(clustered, universe, label="clustered_vs_universe")
            set_tab.to_csv(os.path.join(self.out, f"{sid}_set.tsv"), sep="\t", index=False)
            summary.append(dict(base, analysis="set", study="clustered_vs_universe", **c))
            tabs = []
            for set_name, s in sets.items():
                t, c = enr.run(s["genes"], clustered, label=set_name)
                t.insert(0, "cluster", set_name.rsplit("_cluster", 1)[-1])
                tabs.append(t)
                summary.append(dict(base, analysis="cluster", study=set_name,
                                    medoid=s["description"].replace("medoid=", ""), **c))
            clus = pd.concat(tabs, ignore_index=True) if tabs else pd.DataFrame()
            clus.to_csv(os.path.join(self.out, f"{sid}_clusters.tsv"), sep="\t", index=False)
            if len(clus) and (clus.q < self.cfg.alpha).any():
                plotting.save(plotting.plot_enrichment_dots(
                    clus, alpha=self.cfg.alpha, top=self.cfg.top_terms_plot,
                    title=f"{sid}: GO enrichment per cluster (background: clustered genes)"),
                    os.path.join(self.out, "figures", f"{sid}_clusters"))
            n_sig = sum(r["terms_significant"] for r in summary if r["set"] == sid)
            print(f"{sid}: {len(clustered)} clustered genes, {len(sets)} clusters, "
                  f"{n_sig} significant terms")
        log.close()
        return pd.DataFrame(summary)


def run(dataset: str, tool: str, output: str, given: dict, lineages=None, go_dir: str = GO_ROOT,
        download: bool = False, **cfg) -> pd.DataFrame:
    config = EnrichmentConfig(**cfg)
    chain = runs.resolve_chain(output, dataset, "cluster_run", given)
    clu_dir = runs.stage_dir(output, dataset, "clusters", chain)
    gene_dir = os.path.join(clu_dir, "gene_sets")
    name = run_name(config)
    out_dir = runs.stage_dir(output, dataset, "enrichment", chain + [name])
    codes = runs.wanted_codes(dataset, tool, lineages)
    if not runs.set_files(gene_dir, dataset, tool, codes, suffix=".gmt"):
        raise FileNotFoundError(f"no gene set in {gene_dir} for {dataset}/{tool}")
    if download:
        GOResources.download(go_dir)
    res = GOResources.load(root=go_dir, exclude_iea=config.exclude_iea)
    runs.clear_outputs(out_dir, dataset, tool, codes)
    write_config(out_dir, stage="enrichment", run=name, dataset=dataset, tool=tool,
                 upstream=dict(zip(runs.CHAIN, chain)), config=asdict(config), go=res.info(),
                 backgrounds=dict(set="clustered genes vs genes with a tested axis (universe)",
                                  cluster="each cluster vs all clustered genes of the set"))
    summary = SetEnrichment(gene_dir, out_dir, res, config).run(dataset, tool, codes)
    write_table(os.path.join(out_dir, "summary.tsv"), summary, dataset, tool, SUMMARY_COLUMNS,
                codes=None if codes is None else list(codes))
    print(f"wrote {out_dir}")
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description="S9 GO enrichment of a cluster run")
    runs.add_common_args(p, "cluster_run")
    p.add_argument("--ontologies", nargs="+", default=["BP"], choices=list(NAMESPACES))
    p.add_argument("--download", action="store_true", help="download the GO files first (needs internet)")
    p.add_argument("--go-dir", default=GO_ROOT, help="root holding <YYYY-MM-DD>/go-basic.obo and mgi.gaf")
    p.add_argument("--exclude-iea", action="store_true")
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--min-term-size", type=int, default=10)
    p.add_argument("--max-term-size", type=int, default=500)
    a = p.parse_args(argv)
    try:
        run(a.dataset, a.tool, a.output, runs.given_runs(a), a.lineage, go_dir=a.go_dir,
            download=a.download, ontologies=tuple(a.ontologies), exclude_iea=a.exclude_iea,
            alpha=a.alpha, min_term_size=a.min_term_size, max_term_size=a.max_term_size)
    except (FileNotFoundError, ValueError, KeyError) as e:
        sys.exit(f"error: {e}")


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    main()
