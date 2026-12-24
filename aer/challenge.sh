#!/usr/bin/env bash
# Run from the repository root after following aer/SETUP.md.
set -euo pipefail
: "${AER:?Set AER to the root of the data drive}"
out="${CHALLENGE:-$AER/runs/challenge}"
export JAX_PLATFORMS="${JAX_PLATFORMS:-cpu}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
text="${TEXT:-aer/assets/prompts.pt}"
seed="${SEED:-0}"
suffix=""
if [[ "$seed" != 0 ]]; then suffix="-s$seed"; fi
flight=()
if [[ -n ${PORT:-} ]]; then flight+=(--port "$PORT"); fi
mkdir -p "$out"

generate() {
    local name=$1 layout=$2 batches=$3
    shift 3
    python -m aer.data --out "$out/$name" --layout "$layout" --batches "$batches" "$@"
    python -m aer.forks --data "$out/$name"
}

fit() {
    local name=$1
    local size=tiny mode=fork rooms=double steps=24000 lr=0.00035
    local init="" aug=0.85 stop=1 weight=0.16 visual=0 aux=0.18
    local -a options=()
    case "$name" in
        single) options+=(--data "$out/reach"); steps=18000; aug=0 ;;
        low) options+=(--data "$out/view"); steps=18000; aug=0 ;;
        single-bc) options+=(--data "$out/reach"); steps=18000; aug=0; mode=fork_bc ;;
        transfer) options+=(--data "$out/reach" --init aer/assets/tiny-fork.pt)
            steps=10000; aug=0; lr=0.00015 ;;
        initial) ;;
        initial-clean) aug=0 ;;
        initial-bc) mode=fork_bc ;;
        initial-micro) size=micro ;;
        initial-micro-bc) size=micro; mode=fork_bc ;;
        from-single) init=single; steps=16000; lr=0.00018 ;;
        exit|exit-bc)
            rooms=routes; steps=6000; lr=0.00008; stop=0.78; init=tuned
            if [[ $name == exit-bc ]]; then init=tuned-bc; mode=fork_bc; fi
            options+=(--recovery "$out/paired/loft" --recovery "$out/exitbank")
            ;;
        weak|off)
            rooms=routes; steps=6000; lr=0.00008; stop=0.78; init=tuned
            if [[ $name == weak ]]; then aux=0.018; else aux=0; fi
            options+=(--recovery "$out/paired/loft")
            ;;
        high|loft|high-bc|loft-bc)
            rooms=routes; steps=6000; lr=0.00008; stop=0.78; init=tuned
            if [[ $name == *-bc ]]; then init=tuned-bc; mode=fork_bc; fi
            options+=(--recovery "$out/paired/${name%-bc}")
            ;;
        direct) rooms=routes ;;
        direct-bc) rooms=routes; mode=fork_bc ;;
        direct-no-forward) rooms=routes; weight=0 ;;
        tuned|tuned-bc|tuned-micro|tuned-micro-bc|no-margin|visual|corrected)
            rooms=routes; steps=12000; lr=0.00012; stop=0.78; init=initial
            case "$name" in
                tuned-bc) mode=fork_bc; init=initial-bc ;;
                tuned-micro) size=micro; lr=0.00014; init=initial-micro ;;
                tuned-micro-bc) size=micro; mode=fork_bc; lr=0.00014; init=initial-micro-bc ;;
                no-margin) stop=1 ;;
                visual) visual=0.5 ;;
                corrected) options+=(--recovery "$out/recwide" --recovery "$out/recroutes") ;;
            esac ;;
        *) echo "Unknown training run $name" >&2; exit 2 ;;
    esac
    case "$name" in
        single|low|single-bc|transfer) ;;
        *) options+=(--data "$out/reach" --extra-data "$out/$rooms") ;;
    esac
    if [[ -n $init ]]; then options+=(--init "$out/$init$suffix/best.pt"); fi
    python -m aer.train --text "$text" --variant "$size" --mode "$mode" --out "$out/$name$suffix" \
        --batch 192 --frames 3 --steps "$steps" --every 1000 --lr "$lr" --aux "$aux" --seed "$seed" \
        --fork-weight "$weight" --visual-forks "$visual" --augment "$aug" --stop-margin "$stop" \
        "${options[@]}"
}

case ${1:-help} in
    data)
        generate reach wide 20 --high
        generate double slalom 16
        generate routes routes 16
        ;;
    lower) generate view wide 20 --survey ;;
    exits) python -m aer.data --exit-recovery --batches 6 --out "$out/exitbank" ;;
    screen)
        for level in high loft; do
            python -m aer.data --layout screen --batches 10 --"$level" --out "$out/${level}bank"
        done
        python -m aer.match --high "$out/highbank" --loft "$out/loftbank" --out "$out/paired"
        ;;
    train)
        shift
        if (( $#==0 )); then echo "Specify at least one training run" >&2; exit 2; fi
        for name in "$@"; do fit "$name"; done
        ;;
    recover)
        for layout in wide routes; do
            python -m aer.recover --checkpoint "$out/initial$suffix/best.pt" --text "$text" \
                --out "$out/rec$layout" --layout "$layout" --batch 1024 --batches 6 \
                --device cuda --level 1 --beta 0.15
        done
        ;;
    followup)
        shift
        python -m aer.evaluate "$@" "${flight[@]}" --layout tall mixed slalom parallel --count 1024 \
            --split repeat --index 1 --modes normal stack --text "$text" --out "$out/followup"
        ;;
    validate|test|confirm|repeat)
        split=$1; shift
        if (( $#==0 )); then echo "Supply one or more checkpoints" >&2; exit 2; fi
        if [[ $split == confirm || $split == repeat ]]; then
            python -m aer.evaluate "$@" "${flight[@]}" --layout tall mixed slalom parallel --count 1024 \
                --split "$split" --modes normal stack --text "$text" --out "$out/$split"
        elif [[ $split == validate ]]; then
            python -m aer.evaluate "$@" "${flight[@]}" --layout wide slalom parallel --count 512 \
                --split validation --modes normal stack --text "$text" --out "$out/validation"
        else
            python -m aer.evaluate "$@" "${flight[@]}" --layout mixed slalom parallel --count 1024 \
                --split final hard --modes normal stack --text "$text" --out "$out/test"
        fi
        ;;
    probe)
        shift
        for data in reach routes; do
            python -m aer.probe --checkpoints "$@" --device cuda \
                --forks "$out/$data/forks-validation.npz" --out "$out/probe-$data.json"
        done
        ;;
    *) echo "See aer/CHALLENGE.md for data, train, recover, validate, test and probe commands." ;;
esac
