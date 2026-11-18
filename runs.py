"""
Run folders of the stages after gene_labels: shared by portraits, distances, clustering,
evaluation and enrichment.

Every stage writes into a folder named after its own settings, nested under the run it read
(the convention of lineage.py, lineage_fit*.py and gene_labels.py):

    <output>/<dataset>/lineage_domain/<domain>/
    <output>/<dataset>/lineage_fit/<domain>/<engine>/<fit>/
    <output>/<dataset>/gene_labels/<domain>/<engine>/<fit>/<label>/
    <output>/<dataset>/portraits/<domain>/<engine>/<fit>/<label>/<portrait>/
    <output>/<dataset>/distances/<...>/<portrait>/<distance>/
    <output>/<dataset>/clusters/<...>/<distance>/<cluster>/
    <output>/<dataset>/evaluation/<...>/<cluster>/<evaluation>/
    <output>/<dataset>/enrichment/<...>/<cluster>/<enrichment>/

Each script takes the upstream run names as options (--domain-run, --fit-run, --label-run,
--portrait-run, --distance-run, --cluster-run); a missing one defaults to the only run there is.

Portraits are split by dimension, so the unit after S4 is a *set*: `<code>__<dim>` with dim
3d (genes with an enhancer link: E, P, D), 2d (genes without: E, P) or all (no split).
"""
from __future__ import annotations

import glob
import json
import os
import shutil

from lineage import CONFIG, OUTPUT, TOOLS, choose_run, experiment_code, resolve_domain_run
from gene_labels import resolve_fit_run

CHAIN = ("domain_run", "fit_run", "label_run", "portrait_run", "distance_run", "cluster_run",
         "eval_run")
STAGE_OF = {"label_run": "gene_labels", "portrait_run": "portraits",
            "distance_run": "distances", "cluster_run": "clusters", "eval_run": "evaluation"}
SET_SEP = "__"


def flag(key: str) -> str:
    return "--" + key.replace("_", "-")


def stage_dir(output: str, dataset: str, stage: str, chain) -> str:
    return os.path.join(output, dataset, stage, *chain)


def _resolve(output, dataset, stage, chain, given, key) -> str:
    root = stage_dir(output, dataset, stage, chain)
    if given:
        if not os.path.isdir(os.path.join(root, given)):
            raise FileNotFoundError(f"no {stage} run {os.path.join(root, given)}")
        return given
    found = sorted(os.path.basename(d) for d in glob.glob(os.path.join(root, "*"))
                   if os.path.isfile(os.path.join(d, CONFIG)))
    return choose_run(found, f"{stage} run", root, flag(key))


def resolve_chain(output: str, dataset: str, upto: str, given: dict) -> list:
    """Run names from the domain run up to and including `upto` (a CHAIN key)."""
    chain = [resolve_domain_run(output, dataset, given.get("domain_run"))]
    chain.append(resolve_fit_run(output, dataset, chain[0], given.get("fit_run")))
    for key in CHAIN[2:CHAIN.index(upto) + 1]:
        chain.append(_resolve(output, dataset, STAGE_OF[key], chain, given.get(key), key))
    return chain[:CHAIN.index(upto) + 1]


def add_common_args(p, upto: str) -> None:
    """--dataset, --tool, --output, --lineage and the upstream run options up to `upto`."""
    p.add_argument("--dataset", type=str, required=True)
    p.add_argument("--tool", type=str, required=True, choices=TOOLS)
    p.add_argument("--output", type=str, default=OUTPUT)
    p.add_argument("--lineage", type=str, nargs="+", default=None,
                   help="lineage name(s) or experiment code(s) (default: every lineage)")
    for key in CHAIN[:CHAIN.index(upto) + 1]:
        p.add_argument(flag(key), type=str, default=None,
                       help=f"{key.replace('_', ' ')} to read (default: the only one there is)")


def given_runs(args) -> dict:
    return {k: getattr(args, k) for k in CHAIN if hasattr(args, k)}


def read_config(folder: str) -> dict:
    path = os.path.join(folder, CONFIG)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} is missing")
    with open(path) as fh:
        return json.load(fh)


# ----------------------------------------------------------------------- codes and sets
def wanted_codes(dataset: str, tool: str, lineages) -> set | None:
    """Experiment codes asked for with --lineage (names or codes); None = all."""
    if not lineages:
        return None
    return {x if x.startswith(f"{dataset}-{tool}-") else experiment_code(dataset, tool, x)
            for x in lineages}


def set_id(code: str, dim: str) -> str:
    return f"{code}{SET_SEP}{dim}"


def split_set(sid: str) -> tuple[str, str]:
    code, dim = sid.rsplit(SET_SEP, 1)
    return code, dim


def code_files(folder: str, dataset: str, tool: str, codes=None, suffix: str = ".h5ad") -> list:
    """Files <code><suffix> of (dataset, tool) in folder, restricted to `codes` if given."""
    out = []
    for f in sorted(glob.glob(os.path.join(folder, f"{dataset}-{tool}-*{suffix}"))):
        code = os.path.basename(f)[:-len(suffix)]
        if codes is None or code in codes:
            out.append(f)
    return out


def set_files(folder: str, dataset: str, tool: str, codes=None, suffix: str = ".h5ad") -> list:
    """Files <set><suffix> of (dataset, tool) in folder, restricted to the sets of `codes`."""
    out = []
    for f in sorted(glob.glob(os.path.join(folder, f"{dataset}-{tool}-*{SET_SEP}*{suffix}"))):
        sid = os.path.basename(f)[:-len(suffix)]
        if codes is None or split_set(sid)[0] in codes:
            out.append(f)
    return out


def clear_outputs(folder: str, dataset: str, tool: str, codes=None) -> None:
    """Delete the files and per-set folders of (dataset, tool) -- of `codes` only if given -- in
    folder and its direct subfolders: the previous run with the same settings."""
    for f in glob.glob(os.path.join(folder, f"{dataset}-{tool}-*")) + \
            glob.glob(os.path.join(folder, "*", f"{dataset}-{tool}-*")):
        name = os.path.basename(f)
        if codes is None or any(name.startswith(c + SET_SEP) or name.startswith(c + ".")
                                for c in codes):
            if os.path.isdir(f) and not os.path.islink(f):
                shutil.rmtree(f)
            else:
                os.remove(f)
