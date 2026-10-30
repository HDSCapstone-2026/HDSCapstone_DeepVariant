#!/bin/bash
# Collect a finished run's results into training_evaluation_results/<label>/ and pack them as <label>.tar.gz.
#   tables:  happy_<label>.csv (per-sample hap.py), <label>_pooled.csv, tune_<label>.csv, timing_<label>.csv
#   figures: <label>_recall.png (stock vs fine-tuned), <label>_tune.png and tune_<label>_recall.png (validation curves)
#   model:   best EMA checkpoint, ONNX, TensorRT engine;  vcfs: per-sample stock/fine-tuned VCFs
#   logs:    run_notes.txt, Nextflow traces/reports/log
# Usage (from the launch folder, after the run finishes):
#   bash collect_results.sh <label> ["<test set description>"]
#   e.g. bash collect_results.sh full_cohort "125 1KGP exomes, 1000G truth"
# RUN=<nextflow run name> selects a run other than the last one.
set -uo pipefail

LABEL=${1:?usage: collect_results.sh <label> ["<test set description>"]}
TEST=${2:-"1KGP test exomes"}
RUN=${RUN:-last}
HERE=$(dirname "$(readlink -f "$0")")
BASE=${DV_SCRATCH:?set DV_SCRATCH first}
EVID=$BASE/training_evaluation_results
OUT=$EVID/$LABEL
[ -e "$OUT" ] && { echo "$OUT already exists; pick a new label or remove it" >&2; exit 1; }
mkdir -p "$OUT/model" "$OUT/vcfs" "$OUT/logs"

LOG=$(mktemp)
nextflow log "$RUN" -f workdir,name,status > "$LOG" || { echo "nextflow log $RUN failed; run this from the launch folder" >&2; exit 1; }
# work dir of the last finished task whose name matches a pattern
wd() { awk -F'\t' -v p="$1" '$2 ~ p && ($3 == "COMPLETED" || $3 == "CACHED") {w = $1} END {print w}' "$LOG"; }

T=$(wd '^Train [(]')
E=$(wd '^ExportSavedModel [(]')
[ -n "$T" ] || { echo "no finished Train task in run $RUN" >&2; exit 1; }

# ---- run notes ---------------------------------------------------------------------------
{
    echo "label:      $LABEL"
    echo "collected:  $(date -u '+%Y-%m-%d %H:%M UTC') on $(hostname)"
    echo "run:        $(nextflow log | awk -F'\t' -v r="$RUN" 'r == "last" {l = $0} $3 ~ r {l = $0} END {print l}' | tr -s '\t ' ' ')"
    echo "git commit: $(git -C "$BASE" rev-parse --short HEAD 2>/dev/null)"
    echo "test set:   $TEST"
    echo
    echo "== tasks by process and status"
    nextflow log "$RUN" -f process,status | sort | uniq -c
    echo
    echo "== failed or skipped tasks (samples dropped after all retries)"
    awk -F'\t' '$3 == "FAILED" || $3 == "ABORTED" {print $3, $2}' "$LOG" | sort -u
    echo
    echo "== freezing"
    grep -h FREEZE "$T/.command.log" || echo "no FREEZE line (all layers trainable)"
    echo
    echo "== examples"
    for s in train tune; do
        [ -f "$T/$s.dataset_config.pbtxt" ] && echo "$s: $(grep num_examples "$T/$s.dataset_config.pbtxt" | awk '{print $2}')"
    done
    echo
    echo "== exported checkpoint"
    [ -n "$E" ] && grep -h Exporting "$E/.command.err"
} > "$OUT/run_notes.txt" 2>&1

# ---- model ---------------------------------------------------------------------------------
CKPT=$(grep -h Exporting "$E/.command.err" 2>/dev/null | awk '{print $2}' | tail -1)
[ -n "$CKPT" ] && cp "$T/$CKPT".* "$OUT/model/" 2>/dev/null
O=$(wd '^ConvertOnnx [(]');    [ -n "$O" ] && cp "$O"/*.onnx "$OUT/model/" 2>/dev/null
B=$(wd '^BuildPbEngine [(]');  [ -n "$B" ] && cp "$B"/*.eng  "$OUT/model/" 2>/dev/null
cp "$T"/*.dataset_config.pbtxt "$T"/train_local.pbtxt "$T"/tune_local.pbtxt "$OUT/model/" 2>/dev/null

# ---- per-sample VCFs (not the gVCFs) -------------------------------------------------------
awk -F'\t' '$2 ~ /^StreamCall \(/ && ($3 == "COMPLETED" || $3 == "CACHED") {print $1}' "$LOG" | while read -r w; do
    cp "$w"/*_stock.vcf.gz* "$w"/*_finetuned.vcf.gz* "$OUT/vcfs/" 2>/dev/null
done

# ---- hap.py, per sample ----------------------------------------------------------------------
{
    echo "sample,model,type,truth_total,tp,fn,query_total,fp,recall,precision,f1"
    awk -F'\t' '$2 ~ /^HapPyEval \(/ && ($3 == "COMPLETED" || $3 == "CACHED") {print $1 "\t" $2}' "$LOG" |
    while IFS=$'\t' read -r w n; do
        t=$(echo "$n" | sed 's/.*(//; s/)//')                      # e.g. HG01140_exome_finetuned
        grep -hE '^(SNP|INDEL),PASS' "$w"/*.summary.csv | cut -d, -f1,3-7,11,12,14 | sed "s/^/${t%%_*},${t##*_},/"
    done | sort
} > "$OUT/happy_$LABEL.csv"

# ---- validation (tune) curve from the Train log ----------------------------------------------
awk '/tune\/f1_weighted/{
  if (match($0,/\] \[[0-9]+\]/)) printf "%s", substr($0,RSTART+3,RLENGTH-4)
  n=split($0,a,/[ ,{}]+/)
  for(i=1;i<=n;i++) if (a[i] ~ /^tune\/(f1_weighted|recall_homref|recall_het|recall_homalt|precision_het|precision_homalt)/) printf " %s", a[i]
  print "" }' "$T/.command.log" > "$OUT/tune_$LABEL.txt"

cp trace*.txt report*.html .nextflow.log "$OUT/logs/" 2>/dev/null
rm -f "$LOG"

# ---- tables and figures (plots env: pandas + matplotlib) -------------------------------------
source "${DV_CONDA_SH:?set DV_CONDA_SH first}"
set +u
[ -d "$(conda info --base)/envs/plots" ] || mamba create -y -q -n plots python=3.11 pandas matplotlib
conda activate plots
set -u
cd "$OUT"
python "$HERE/plot_tune.py" "tune_$LABEL.txt" --out "tune_$LABEL" \
    --labels "1000G labels, $LABEL" --set "1KGP validation exomes (1000G labels)" > /dev/null
# score the 1KGP test exomes (1000G truth) and GIAB HG001-HG007 (NIST truth) as separate groups
H="happy_$LABEL.csv"
{ head -1 "$H"; grep -vE '^(sample|HG00[1-7]),' "$H"; } > "happy_${LABEL}_1kgp.csv"
{ head -1 "$H"; grep -E '^HG00[1-7],' "$H"; } > "happy_${LABEL}_giab.csv"
RUNS=(--run "1KGP test|happy_${LABEL}_1kgp.csv|tune_$LABEL.csv|$TEST")
[ "$(wc -l < "happy_${LABEL}_giab.csv")" -gt 1 ] && RUNS+=(--run "GIAB|happy_${LABEL}_giab.csv||HG001-HG007, NIST truth")
python "$HERE/compare_runs.py" "${RUNS[@]}" --out "$LABEL" --region "whole exome"

# per-process time and memory, from every trace file of this launch folder
python - "$LABEL" logs/trace*.txt <<'EOF'
import re, sys, pandas as pd
def minutes(s):
    if not isinstance(s, str) or s in ("-", ""):
        return None
    t = 0.0
    for v, u in re.findall(r"([\d.]+)\s*(ms|s|m|h|d)", s):
        t += float(v) * {"ms": 1 / 60000, "s": 1 / 60, "m": 1, "h": 60, "d": 1440}[u]
    return t
def gb(s):
    m = re.match(r"([\d.]+)\s*([KMGT]?B)", str(s))
    return float(m.group(1)) * {"B": 1e-9, "KB": 1e-6, "MB": 1e-3, "GB": 1, "TB": 1e3}[m.group(2)] if m else None
d = pd.concat([pd.read_csv(f, sep="\t") for f in sys.argv[2:]], ignore_index=True)
d = d[d.status == "COMPLETED"].copy()
d["process"] = d.name.str.replace(r"\s*\(.*", "", regex=True)
d["minutes"], d["peak_gb"] = d.realtime.map(minutes), d.peak_rss.map(gb)
s = d.groupby("process").agg(tasks=("name", "count"), median_min=("minutes", "median"), max_min=("minutes", "max"),
                             total_hours=("minutes", lambda x: x.sum() / 60), max_peak_gb=("peak_gb", "max")).round(2)
s.to_csv(f"timing_{sys.argv[1]}.csv")
print(s.to_string())
EOF

cd "$EVID"
tar czf "$LABEL.tar.gz" "$LABEL"
echo
echo "wrote $OUT ($(du -sh "$OUT" | cut -f1)), packed as $EVID/$LABEL.tar.gz ($(du -sh "$LABEL.tar.gz" | cut -f1))"
echo "check $OUT/run_notes.txt, then copy to your Mac with:"
echo "  mkdir -p ~/training_evaluation_results && rsync -av <instance name>:$EVID/$LABEL.tar.gz ~/training_evaluation_results/"
