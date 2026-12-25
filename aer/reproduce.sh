#!/usr/bin/env bash
# Run inside the container from the repository root. Only the explicit demo path
# can point at published policies. All experimental stages share a fresh RUN.
set -euo pipefail
export AER="${AER:-/nav}"
export RUN="${RUN:-$AER/runs}"
export JAX_PLATFORMS=cpu OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" OPENBLAS_NUM_THREADS=1
[[ "$RUN" = /* && "$RUN" != / ]] || { echo "Use an absolute RUN directory" >&2; exit 2; }
bench="$RUN/bench"
pkg="$RUN/package"
mkdir -p "$RUN"
flight=()
if [[ -n ${PORT:-} ]]; then flight=(--port "$PORT"); fi

prepare() {
    python -m aer.setup_refs --root "$AER" --siglip --verify --smoke
    python -m aer.language --model "$AER/models/siglip-base-patch16-224" \
        --out "$RUN/prompts.pt" --device cpu
    python -m aer.inspect_model --check > "$RUN/parameters.json"
}

bank() {
    local name=$1 layout=$2 batches=$3
    shift 3
    python -m aer.data --out "$RUN/$name" --layout "$layout" --batches "$batches" "$@"
    python -m aer.forks --data "$RUN/$name"
}

data() {
    if [[ -n $(ls -A "$RUN") ]]; then
        echo "Use a new, empty RUN to prevent reusing data or policies" >&2
        exit 2
    fi
    prepare
    bank reach wide 20 --high
    bank double slalom 16
    bank routes routes 16
    python -m aer.data --layout screen --batches 10 --high --out "$RUN/highbank"
    python -m aer.data --layout screen --batches 10 --loft --out "$RUN/loftbank"
    python -m aer.match --high "$RUN/highbank" --loft "$RUN/loftbank" --out "$RUN/paired"
    python -m aer.data --exit-recovery --batches 6 --out "$RUN/exitbank"
    python -m aer.novelty --data "$RUN" --out "$bench/audit.json"
    python -m aer.memory --data "$RUN" --out "$bench/memory"
    python -m aer.reference --out "$bench/reference.json"
}

train_one() {
    local seed=$1 method=$2 mode=fork suffix=""
    [[ $seed =~ ^[012]$ && $method =~ ^(bc|jepa)$ ]] || exit 2
    if [[ $method == bc ]]; then mode=fork_bc; suffix=-bc; fi
    if [[ $seed != 0 ]]; then suffix+="-s$seed"; fi
    local init="$RUN/initial$suffix" tune="$RUN/tuned$suffix"
    local -a common=(--text "$RUN/prompts.pt" --variant tiny --mode "$mode" --data "$RUN/reach"
        --batch 192 --frames 3 --every 1000 --aux 0.18 --seed "$seed"
        --fork-weight 0.16 --visual-forks 0 --augment 0.85)
    python -m aer.train "${common[@]}" --out "$init" --extra-data "$RUN/double" \
        --steps 24000 --lr 0.00035 --stop-margin 1
    python -m aer.train "${common[@]}" --out "$tune" --extra-data "$RUN/routes" \
        --steps 12000 --lr 0.00012 --stop-margin 0.78 --init "$init/best.pt"
    python -m aer.train "${common[@]}" --out "$RUN/exit$suffix" --extra-data "$RUN/routes" \
        --steps 6000 --lr 0.00008 --stop-margin 0.78 --init "$tune/best.pt" \
        --recovery "$RUN/paired/loft" --recovery "$RUN/exitbank"
}

train() {
    [[ -s $bench/audit.json && -s $RUN/prompts.pt ]] || { echo "Run data first" >&2; exit 2; }
    if (( $# == 2 )); then train_one "$@"; return; fi
    if (( $# != 0 )); then echo "train [seed method]" >&2; exit 2; fi
    for seed in 0 1 2; do
        for method in jepa bc; do train_one "$seed" "$method"; done
    done
}

pack() {
    python -m aer.package --root "$RUN"
    python -m aer.curves --root "$RUN"
}

evaluate() {
    local -a common=(--assets "$pkg" --seeds 0 1 2 "${flight[@]}" "$@")
    python -m aer.generalize "${common[@]}" --out "$bench"
    python -m aer.generalize "${common[@]}" --out "$bench/memory" --memory \
        --audit "$bench/memory/membership.json"
}

boundary() {
    if (( $# == 0 )); then
        for tag in jepa bc; do boundary "$tag"; done
        return
    fi
    local policy=$1
    shift
    if (( $# == 0 )); then set -- 0 1 2; fi
    python -m aer.boundary --assets "$pkg" --root "$bench" --policy "$policy" \
        --seeds "$@" "${flight[@]}"
}

report() {
    python -m aer.holdout_stats --root "$bench" --assets "$pkg" --seeds 0 1 2 --memory \
        --physics --out "$RUN/generalization.json"
    python -m aer.boundary --assets "$pkg" --root "$bench" --summarize
    python -m aer.gallery --root "$bench/seed0" --out "$RUN/flight.html"
}

demo() {
    local source=${1:-$pkg}
    python -m aer.package --verify "$source"
    python -m aer.pilot --checkpoint "$source/jepa-s0.pt" --text "$source/prompts.pt" \
        --export "$RUN/pilot.pt" --benchmark
    python -m aer.fly --checkpoint "$RUN/pilot.pt" --instruction "please fly up to the blue door" \
        --split holdout --layout switchback --room 0 --out "$RUN/onboard.mp4" "${flight[@]}"
}

replay() {
    local source=${1:-aer/assets}
    if [[ -n $(ls -A "$RUN") ]]; then echo "Use a separate empty RUN for replay" >&2; exit 2; fi
    python -m aer.generalize --assets "$source" --out "$bench" --seeds 0 1 2 "${flight[@]}"
    python -m aer.holdout_stats --root "$bench" --assets "$source" --seeds 0 1 2 \
        --out "$RUN/generalization.json"
    python -m aer.gallery --root "$bench/seed0" --out "$RUN/flight.html"
}

video() {
    python -m aer.movie --suite "$bench/seed0" --rooms 0 1 --out "$RUN/generalization.mp4" --device cuda
    python -m aer.movie --suite "$bench/seed0" --first-failure 2 --out "$RUN/failures.mp4" --device cuda
    python -m aer.preview --root "$bench/seed0" --movie "$RUN/generalization.mp4" --out "$RUN/generalization.gif"
}

case ${1:-help} in
    all) data; train; pack; evaluate; boundary; report; demo; video ;;
    data|train|pack|evaluate|boundary|report|demo|replay|video)
        cmd=$1; shift; "$cmd" "$@" ;;
    *) echo "Usage: bash aer/reproduce.sh all|data|train [0|1|2 jepa|bc]|pack|evaluate|boundary|report|demo|replay|video" >&2
       exit 2 ;;
esac
