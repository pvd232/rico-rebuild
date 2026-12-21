#!/usr/bin/env bash
# Run from the RICO checkout with the pinned VIPER environment activated.
set -euo pipefail
: "${MIL_MANIFEST:?Set the path to the shared frozen MIL manifest}"
: "${ANNOTATIONS_URL:?Set the URL for the pinned annotation ZIP}"
: "${LOG_DIR:?Set a new directory for the logs}"
mkdir -p "$LOG_DIR"
export LOG_DIR OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
input=experiments/hopfield_certification_20261007_inputs/runs/frozen/01M4BH34VA83GDRGGCXCM98N7J/model_inputs.json
for setting in '1 64' '1000 64' '100000 128'; do
    read -r penalty width <<< "$setting"
    if ! compgen -G "experiments/paper_sweep_inputs_p${penalty}_w${width}/runs/expanded/*/model_inputs.json" >/dev/null; then
        python -m rico.commands.prepare_hopfield_keywords --hopfield "$input" --mil "$MIL_MANIFEST" \
            --url "$ANNOTATIONS_URL" --penalty "$penalty" --width "$width"
    fi
done
unset RICO_DATA_TOKEN
run_seed() {
    local arm=$1 seed=$2 grid=standard inputs="paper_sweep_inputs_$1"
    local id="paper_sweep_${arm}_${seed}"
    if [[ "$arm" == restricted ]]; then
        inputs=paper_keywords_inputs
        grid=restricted
    fi
    local manifests=(experiments/"$inputs"/runs/expanded/*/model_inputs.json)
    [[ ${#manifests[@]} == 1 && -s "${manifests[0]}" ]] || return 1
    if [[ -f "$LOG_DIR/$id.exit" && $(cat "$LOG_DIR/$id.exit") == 0 ]]; then return 0; fi
    date -u "+Start %T $id"
    local rc=0
    python -m rico.commands.publish_hopfield_benchmark --prepared --candidate-only \
        --objective calibrated --seed "$seed" --donor-grid "$grid" \
        --model-inputs "${manifests[0]}" --experiment-id "$id" > "$LOG_DIR/$id.log" 2>&1 || rc=$?
    echo "$rc" > "$LOG_DIR/$id.exit"
    date -u "+Finish %T $id $rc"
    return "$rc"
}
export -f run_seed
for arm in p1_w64 p1000_w64 p100000_w128 restricted; do
    for seed in 123457 123458 123459; do echo "$arm $seed"; done
done | xargs -n2 -P "${JOBS:-3}" bash -c 'run_seed "$@"' run
