#!/bin/bash
#SBATCH --job-name=greta
#SBATCH --output=logs/greta_%x_%j.out
#SBATCH --error=logs/greta_%x_%j.err
#SBATCH --mem=64G
#SBATCH --cpus-per-task=16
#SBATCH --partition=serics_gpu
#
# Every experiment of the paper, as one script. Run it from the code folder (greta/greta.sh) or
# from a copy next to it:
#     <root>/greta.sh      this script
#     <root>/greta/        code, container/, output/, logs/
# The code folder is found from the script's location; set PROJECT to override it.
#
# Usage (from anywhere; each step submits its own Slurm jobs and prints their ids):
#     ./greta.sh <step> [dataset ...]       datasets: share_seq (default)
#
# Steps, in pipeline order (each reads the outputs of the previous ones):
#     preprocess   RNA/ATAC preprocessing of each dataset                       preprocessing.<dataset>
#     ti           embedding, Palantir, CellRank, GRETA input MuData            preprocessing.ti_* / build_mudata
#     domain       lineage domains: baseline + robustness settings (K, alpha)   lineage
#     fit          main fit, B = 10000, and its gene labels (binned and gene)   lineage_fit, gene_labels
#     sweep        robustness sweep of the fit around the baseline (B = 1000);  lineage_fit, gene_labels
#                  not reported in the paper; two of its fits are the engines' reference (see SWEEP)
#                  B x seed, K, penalty order, n_lambda, domain alpha
#     engines      share_seq/CellRank fit with pyGAM (B = 20) and mgcv          other_tests.pygam_fit, .compare_pygam,
#                  (B = 20, 1000), compared with regcurve (needs sweep)         other_tests.lineage_fit_mgcv (rust.sif)
#                  engine comparison, not reported in the paper (see step_engines)
#     downstream   portraits, distances, clustering, evaluation, sensitivity    portraits ... clustering_sensitivity
#                  arms: l2 + Ward, l2 + k-medoids (main), elastic + average
#     chromatin    contribution of chromatin (B = 1000), then BH over the run   chromatin.structural(_bh)
#     figures      paper figures 1-3 and the share of straight fits (share_seq)  plots/*
#     hyper        share_seq only: hyperparameter exploration, one job per variant   preprocessing.share_seq (gagam),
#                  (HYPER: K, detection, distal range); each variant in its own       build_mudata, lineage ...
#                  root output/hyper/<variant>, main chain with k-medoids, B = 10000  evaluation
#     ti_figure    share_seq CellRank TI overview (fate map, pseudotime per cell type, marker scores)  plots/figure_share_seq/figure_share_seq_ti.py
#     hyper_figures  comparison of every variant with the main analysis              hyperparams_check/hyper_figure.py
#     all          preprocess ... figures in order (not hyper), each waiting for the previous one (afterok)
#
# Environment: N_PERM_CHROMATIN (default 1000), PROJECT, CONTAINER.
# Inside a job the script is called with STEP, DATASET and TOOL set; a failed call is reported, the
# job goes on and exits non-zero at the end, so later steps submitted with afterok do not start.

set -uo pipefail
SCRIPT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)/$(basename "${BASH_SOURCE[0]}")
[ -n "${SLURM_JOB_ID:-}" ] && SCRIPT=${GRETA_SCRIPT:-$SCRIPT}       # sbatch runs a copy of the script
HERE=$(dirname "$SCRIPT")
[ -f "$HERE/lineage.py" ] && DEFAULT_PROJECT=$HERE || DEFAULT_PROJECT=$HERE/greta   # inside or next to the code
PROJECT=${PROJECT:-$DEFAULT_PROJECT}
BIND_ROOT=$(dirname "$PROJECT")
CONTAINER=${CONTAINER:-$PROJECT/container/nc.sif}
NJ=${SLURM_CPUS_PER_TASK:-16}
N_PERM_CHROMATIN=${N_PERM_CHROMATIN:-1000}
TOOLS="cellrank palantir"

# ------------------------------------------------------------------------- run names (main analysis)
DOMAIN=alpha0.1_K20_beta10_qlo0.01_qhi0.99
FIT_MAIN=regcurve/perm10000_nlam60_pen2_mass0.5_cond-none_seed0
LABEL=alpha0.05_det0.05_pvgene_confirmnone
PORTRAIT_L2=genesscreened_flattenfalse_axissigma_centremean_scalerms_grid50_splittrue
PORTRAIT_ELASTIC=genesscreened_flattenfalse_axissigma_centrenone_scalearclength_grid50_splittrue
CLUSTER_KMED=kmedoids_k2-15_init5_min10_seed0
CHAIN_L2=$DOMAIN/$FIT_MAIN/$LABEL/$PORTRAIT_L2/l2/$CLUSTER_KMED

# lineage domain settings: "alpha K"; the first is the baseline (the paper's domain). The others
# (K = 10, 15, 25, 30; alpha = 0.05, 0.2) exist only for the sweep fits that change K or alpha.
DOMAINS="0.1:20 0.1:10 0.1:15 0.1:25 0.1:30 0.05:20 0.2:20"
# ----------------------------------------------------------------------------- robustness sweep
# Not reported in the paper. Each entry is one fit (lineage_fit + gene_labels, both TI tools),
# changing one setting of the main fit (0.1:20:10000:0:2:60, step "fit") at a time:
#     domain_alpha : K : n_perm (B) : seed : penalty_order : n_lambda
# Fields:
#     domain_alpha   membership threshold of the lineage domain (needs the matching DOMAINS entry)
#     K              number of cubic B-spline basis functions
#     n_perm         permutations B of the F-test (main fit: 10000; sweep: 1000 unless varied)
#     seed           seed of the permutations
#     penalty_order  order of the O'Sullivan difference penalty
#     n_lambda       size of the lambda grid searched by REML
# Rows, in order:
#     1-10  B x seed: B = 20, 100, 1000 with seeds 0-2, and B = 500 with seed 0 (stability of the
#           permutation p-values); 0.1:20:20:0:2:60 and 0.1:20:1000:0:2:60 are also the regcurve
#           reference fits of the engines step (pyGAM / mgcv comparison)
#     11-14 K = 10, 15, 25, 30
#     15    penalty order 3
#     16-17 lambda grid of 30 and 120 values
#     18-19 domain alpha = 0.05, 0.2
# Outputs: output/<dataset>/lineage_fit/<domain run>/regcurve/perm<B>_nlam<n_lambda>_pen<order>_mass0.5_cond-none_seed<seed>
SWEEP="0.1:20:20:0:2:60 0.1:20:20:1:2:60 0.1:20:20:2:2:60
       0.1:20:100:0:2:60 0.1:20:100:1:2:60 0.1:20:100:2:2:60
       0.1:20:500:0:2:60
       0.1:20:1000:0:2:60 0.1:20:1000:1:2:60 0.1:20:1000:2:2:60
       0.1:10:1000:0:2:60 0.1:15:1000:0:2:60 0.1:25:1000:0:2:60 0.1:30:1000:0:2:60
       0.1:20:1000:0:3:60 0.1:20:1000:0:2:30 0.1:20:1000:0:2:120
       0.05:20:1000:0:2:60 0.2:20:1000:0:2:60"

# hyperparameter exploration (share_seq): "<variant>:<K>:<min_detect>:<distal bp>"; baseline 20 0.05 250000
HYPER="K10:10:0.05:250000 K15:15:0.05:250000 K25:25:0.05:250000 K30:30:0.05:250000
       det0.01:20:0.01:250000 det0.02:20:0.02:250000 det0.1:20:0.1:250000
       dist50k:20:0.05:50000 dist100k:20:0.05:100000 dist500k:20:0.05:500000"
HYPER_ROOT=output/hyper

domain_run() { echo "alpha$1_K$2_beta10_qlo0.01_qhi0.99"; }

# =================================================================================== inside a job
FAILED=()
run() {                                     # run [container] "command"
    local sif=$CONTAINER
    [ $# -eq 2 ] && { sif=$1; shift; }
    echo "[greta] $(date +%H:%M:%S) $1"
    apptainer exec --bind "$BIND_ROOT:$BIND_ROOT" "$sif" bash -c "$1" \
        || { echo "[greta] FAILED: $1"; FAILED+=("$1"); }
}

step_preprocess() {                         # DATASET
    case "$DATASET" in
        share_seq)    run "python3 -m preprocessing.share_seq --stage all --n-jobs 8" ;;
    esac
}

step_ti() {                                 # DATASET
    local root
    case "$DATASET" in share_seq) root="TAC-1" ;; esac
    run "python3 -m preprocessing.ti_embed --out output/$DATASET --dataset $DATASET --root-celltype '$root' --neighbor-pcs 10 --n-neighbors 30"
    run "python3 -m preprocessing.ti_palantir --out output/$DATASET --n-jobs -1"
    run "python3 -m preprocessing.ti_cellrank --out output/$DATASET --n-jobs 8 --use-petsc"
    for tool in $TOOLS; do run "python3 -m preprocessing.build_mudata --out output/$DATASET --tool $tool"; done
}

step_domain() {                             # DATASET TOOL
    for d in $DOMAINS; do
        IFS=: read -r a k <<< "$d"
        run "python3 -m lineage --dataset $DATASET --tool $TOOL --output output --alpha $a --n-basis $k --beta 10.0 --q-lo 0.01 --q-hi 0.99"
    done
}

fit_and_label() {                           # domain_alpha K n_perm seed penalty_order n_lambda
    local dom fit
    dom=$(domain_run "$1" "$2")
    fit=regcurve/perm$3_nlam$6_pen$5_mass0.5_cond-none_seed$4
    run "python3 -m lineage_fit --dataset $DATASET --tool $TOOL --output output --domain-run $dom --n-perm $3 --n-lambda $6 --penalty-order $5 --min-basis-mass-ratio 0.5 --seed $4"
    run "python3 -m gene_labels --dataset $DATASET --tool $TOOL --output output --domain-run $dom --fit-run $fit --alpha 0.05 --min-detect 0.05"
    [ "$3" -ge 1000 ] && run "python3 -m gene_labels --dataset $DATASET --tool $TOOL --output output --domain-run $dom --fit-run $fit --alpha 0.05 --min-detect 0.05 --pvalue gene"
}

step_fit()   { fit_and_label 0.1 20 10000 0 2 60; }                          # DATASET TOOL
step_sweep() { for s in $SWEEP; do IFS=: read -r a k b seed pen lam <<< "$s"; fit_and_label "$a" "$k" "$b" "$seed" "$pen" "$lam"; done; }

# Engine comparison (other_tests/), not reported in the paper: the same penalised-spline model fitted
# with pyGAM (GCV, B = 20; container nc.sif) and with mgcv-rust (REML, B = 20 and 1000; container
# rust.sif), on share_seq / CellRank and the baseline domain. compare_pygam then compares the fitted
# curves (rmse/sd, correlation, amplitude on a common u grid) and the edf with our regcurve fits of the
# same B, which come from the sweep (0.1:20:20:0:2:60 and 0.1:20:1000:0:2:60): run "sweep" before "engines".
# Outputs: output/share_seq/lineage_fit/<domain>/{pygam,mgcv}/... and output/share_seq/compare_pygam/...
step_engines() {                            # share_seq / cellrank only, baseline domain
    local d="--dataset share_seq --tool cellrank --output output --domain-run $DOMAIN"
    local rc20=regcurve/perm20_nlam60_pen2_mass0.5_cond-none_seed0 rc1000=regcurve/perm1000_nlam60_pen2_mass0.5_cond-none_seed0
    run "python3 -m other_tests.pygam_fit $d --n-perm 20 --seed 0 --n-jobs 8"
    for b in 20 1000; do
        run "$PROJECT/container/rust.sif" "python3 -m other_tests.lineage_fit_mgcv $d --n-perm $b --seed 0 --method REML --n-jobs 8"
    done
    run "python3 -m other_tests.compare_pygam $d --runs $rc20 mgcv/perm20_mass0.5_cond-none_seed0_REML pygam/spl20_GCV_lam0.001-100000x17_perm20_det0.05_grid100_seed0"
    run "python3 -m other_tests.compare_pygam $d --runs $rc1000 mgcv/perm1000_mass0.5_cond-none_seed0_REML"
}

step_downstream() {                         # DATASET TOOL: three arms on the main fit and labels
    local common="--dataset $DATASET --tool $TOOL --output output --domain-run $DOMAIN --fit-run $FIT_MAIN --label-run $LABEL"
    local por dist clu
    run "python3 -m portraits $common --distance l2"
    run "python3 -m distances $common --portrait-run $PORTRAIT_L2 --distance l2 --n-jobs $NJ"
    for method in ward kmedoids; do
        clu=ward_k2-15_min10_seed0; [ $method = kmedoids ] && clu=$CLUSTER_KMED
        run "python3 -m clustering $common --portrait-run $PORTRAIT_L2 --distance-run l2 --method $method --n-jobs $NJ"
        run "python3 -m evaluation $common --portrait-run $PORTRAIT_L2 --distance-run l2 --cluster-run $clu"
        run "python3 -m clustering_sensitivity $common --portrait-run $PORTRAIT_L2 --distance-run l2 --cluster-run $clu"
    done
    por=$PORTRAIT_ELASTIC; dist=elastic_pts50_symtrue; clu=average_k2-15_min10_seed0
    run "python3 -m portraits $common --distance elastic"
    run "python3 -m distances $common --portrait-run $por --distance elastic --n-jobs $NJ"
    run "python3 -m clustering $common --portrait-run $por --distance-run $dist --method average --phases --n-jobs $NJ"
    run "python3 -m evaluation $common --portrait-run $por --distance-run $dist --cluster-run $clu"
    run "python3 -m clustering_sensitivity $common --portrait-run $por --distance-run $dist --cluster-run $clu"
}

step_chromatin() {                          # DATASET TOOL
    run "python3 -m chromatin.structural --dataset $DATASET --tool $TOOL --output output --domain-run $DOMAIN --fit-run $FIT_MAIN --label-run $LABEL --portrait-run $PORTRAIT_L2 --distance-run l2 --cluster-run $CLUSTER_KMED --n-perm $N_PERM_CHROMATIN --n-jobs $NJ"
}

step_chromatin_bh() {
    run "python3 -m chromatin.structural_bh --output output --chain $CHAIN_L2 --run eused_kselect_perm${N_PERM_CHROMATIN}_boot20x0.8_seed0"
}


step_figures() {                            # DATASET (share_seq): the figures and numbers of the paper
    # The paper runs live in output/old_<dataset> (see greta_paper_runs/REPORT.md); set FIG_ROOT=output/<dataset>
    # once the chain has been rerun there. Figures are written to output/<dataset>/lineage_figures.
    local src=${FIG_ROOT:-output/old_$DATASET} out=output/$DATASET/lineage_figures
    run "mkdir -p $out && python3 plots/methods_figure.py $out/methods_overview.svg"            # Figure 1
    run "python3 plots/figure_share_seq/figure_share_seq_results.py --root $src --tool cellrank --out $out"   # Figures 2-4
    for tool in $TOOLS; do run "python3 plots/figure_share_seq/edf_shape.py --root $src --tool $tool"; done   # straight fits
}

step_hyper() {                              # VARIANT (share_seq): own output root, main chain, k-medoids arm
    local spec v k det dist root ds=share_seq main=output/share_seq f tool dom fit lab common
    spec=$(tr ' ' '\n' <<< "$HYPER" | grep "^$VARIANT:") || { echo "unknown variant $VARIANT"; FAILED+=(variant); return; }
    IFS=: read -r v k det dist <<< "$spec"
    root=$HYPER_ROOT/$v; dom=$(domain_run 0.1 "$k"); fit=$FIT_MAIN; lab=alpha0.05_det${det}_pvgene_confirmnone
    rm -rf "$root"; mkdir -p "$root/$ds"
    if [ "$dist" != 250000 ]; then             # new P/D matrices; TI and RNA reused from the main analysis
        for f in atac_annot.h5ad rna.h5ad rna_embedded.h5ad root.json; do ln -s "$PROJECT/$main/$f" "$root/$ds/$f"; done
        for tool in $TOOLS; do for f in pseudotime_$tool.csv membership_$tool.csv states_$tool.csv ti_$tool.json; do
            ln -s "$PROJECT/$main/$f" "$root/$ds/$f"; done; done
        run "python3 -m preprocessing.share_seq --stage gagam --out $root/$ds --distal-distance-max $dist"
        for tool in $TOOLS; do run "python3 -m preprocessing.build_mudata --out $root/$ds --tool $tool"; done
    else
        for tool in $TOOLS; do ln -s "$PROJECT/$main/greta_input_$tool.h5mu" "$root/$ds/"; done
    fi
    if [ "$k" = 20 ] && [ "$dist" = 250000 ]; then   # detection only: reuse the main domain and fit
        mkdir -p "$root/$ds/lineage_domain" "$root/$ds/lineage_fit/$DOMAIN/regcurve"
        ln -s "$PROJECT/$main/lineage_domain/$DOMAIN" "$root/$ds/lineage_domain/$DOMAIN"
        ln -s "$PROJECT/$main/lineage_fit/$DOMAIN/$FIT_MAIN" "$root/$ds/lineage_fit/$DOMAIN/$FIT_MAIN"
    fi
    for tool in $TOOLS; do
        common="--dataset $ds --tool $tool --output $root --domain-run $dom --fit-run $fit --label-run $lab"
        if [ -L "$root/$ds/lineage_domain/$DOMAIN" ]; then :; else
            run "python3 -m lineage --dataset $ds --tool $tool --output $root --alpha 0.1 --n-basis $k --beta 10.0 --q-lo 0.01 --q-hi 0.99"
            run "python3 -m lineage_fit --dataset $ds --tool $tool --output $root --domain-run $dom --n-perm 10000 --n-lambda 60 --penalty-order 2 --min-basis-mass-ratio 0.5 --seed 0"
        fi
        run "python3 -m gene_labels --dataset $ds --tool $tool --output $root --domain-run $dom --fit-run $fit --alpha 0.05 --min-detect $det --pvalue gene"
        run "python3 -m portraits $common --distance l2"
        run "python3 -m distances $common --portrait-run $PORTRAIT_L2 --distance l2 --n-jobs $NJ"
        run "python3 -m clustering $common --portrait-run $PORTRAIT_L2 --distance-run l2 --method kmedoids --n-jobs $NJ"
        run "python3 -m evaluation $common --portrait-run $PORTRAIT_L2 --distance-run l2 --cluster-run $CLUSTER_KMED"
    done
}

step_ti_figure() {                          # DATASET: trajectory-inference overview (first figure)
    run "python3 plots/figure_share_seq/figure_share_seq_ti.py --root output/$DATASET --dataset $DATASET --tool cellrank --out output/$DATASET/lineage_figures"
}

step_hyper_figures() {
    run "python3 hyperparams_check/hyper_figure.py --main output/share_seq --hyper $HYPER_ROOT --out $HYPER_ROOT/figures"
}

if [ -n "${STEP:-}" ]; then
    cd "$PROJECT"
    echo "[greta] $(date +%F_%T) step $STEP ${DATASET:-} ${TOOL:-} on $(hostname)"
    "step_${STEP//-/_}"
    echo "[greta] $(date +%T) done, ${#FAILED[@]} failed call(s)"
    for c in ${FAILED[@]+"${FAILED[@]}"}; do echo "[greta]   $c"; done
    [ ${#FAILED[@]} -eq 0 ]
    exit $?
fi

# ================================================================================== submit mode
STEP_ARG=${1:-}
shift || true
DATASETS=${*:-share_seq}
for ds in $DATASETS; do
    case "$ds" in share_seq) ;; *) echo "unknown dataset $ds"; exit 1 ;; esac
done
mkdir -p "$PROJECT/logs"
DEP=""                                      # afterok dependency on the previous step (step "all")

submit() {                                  # submit <step> <dataset> <tool> [sbatch options]: prints the job id
    local step=$1 ds=$2 tool=$3; shift 3
    sbatch --parsable --job-name="greta_${step}${ds:+_$ds}${tool:+_$tool}${VARIANT:+_$VARIANT}" --chdir="$PROJECT" \
        ${DEP:+--dependency=afterok:$DEP} "$@" \
        --export=ALL,PROJECT="$PROJECT",GRETA_SCRIPT="$SCRIPT",N_PERM_CHROMATIN="$N_PERM_CHROMATIN",STEP="$step",DATASET="$ds",TOOL="$tool",VARIANT="${VARIANT:-}" \
        "$SCRIPT"
}

submit_step() {                             # submits one step; sets IDS to its job ids (colon-separated)
    local s=$1 ids=() ds tool
    case "$s" in
        preprocess|ti)
            for ds in $DATASETS; do ids+=("$(submit "$s" "$ds" "")"); done ;;
        domain|fit|sweep|downstream)
            for ds in $DATASETS; do for tool in $TOOLS; do ids+=("$(submit "$s" "$ds" "$tool")"); done; done ;;
        engines)
            ids+=("$(submit engines share_seq cellrank)") ;;
        chromatin)
            for ds in $DATASETS; do for tool in $TOOLS; do ids+=("$(submit chromatin "$ds" "$tool")"); done; done
            local saved=$DEP; DEP=$(IFS=:; echo "${ids[*]}")
            ids+=("$(submit chromatin_bh "" "" --cpus-per-task=1 --mem=4G)"); DEP=$saved ;;
        hyper)
            local spec
            for spec in $HYPER; do VARIANT=${spec%%:*}; ids+=("$(submit hyper share_seq "")"); done; VARIANT="" ;;
        ti_figure)
            ids+=("$(submit ti_figure share_seq "" --cpus-per-task=1 --mem=16G)") ;;
        hyper_figures)
            ids+=("$(submit hyper_figures share_seq "" --cpus-per-task=1 --mem=16G)") ;;
        figures)
            for ds in $DATASETS; do ids+=("$(submit figures "$ds" "" --cpus-per-task=1 --mem=16G)"); done ;;
        *)  echo "unknown step '$s'; see the header of $SCRIPT"; exit 1 ;;
    esac
    IDS=$(IFS=:; echo "${ids[*]}")
    echo "submitted $s: $IDS"
}

case "$STEP_ARG" in
    all)
        for s in preprocess ti domain fit sweep engines downstream chromatin figures; do
            submit_step "$s"; DEP=$IDS
        done ;;
    "") sed -n '9,39p' "$SCRIPT"; exit 1 ;;
    *)  submit_step "$STEP_ARG" ;;
esac
