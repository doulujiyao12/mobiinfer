#!/usr/bin/env bash
# Package one --omc run in place, or assemble multiple static widths in a fresh suite.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export W
suite=0
if [[ $1 == --suite ]]; then
    suite=1
    W=$(realpath -m "$2")
    shift 2
    test "$#" -ge 1
    mkdir "$W"
else
    test "$#" -eq 1
    W=$(realpath "$1")
fi
graphs=()
files=()
for run in "$@"; do
    run=$(realpath "$run")
    cmp "$run/device/w4a8/x.bin" "$run/device/w4a16/x.bin"
    cmp "$run/device/w4a8/ports.txt" "$run/device/w4a16/ports.txt"
    rows=$(awk '$1 == "in" {print $5}' "$run/device/w4a8/ports.txt")
    [[ "$rows" =~ ^[1-8]$ ]]
    if ((suite)); then
        mkdir -p "$W/device"
        mkdir "$W/device/m$rows"
    fi
    for op in w4a8 w4a16; do
        cmp "$run/$op/model.omc" "$run/device/$op/model.omc"
        test -s "$run/$op/metrics.json"
        graph=$op
        if ((suite)); then
            graph="m$rows/$op"
            mkdir "$W/device/$graph"
            cp "$run/device/$op/"{model.omc,ports.txt,x.bin,y.bin} "$W/device/$graph/"
        fi
        graphs+=("$graph")
        files+=("$graph/"{model.omc,ports.txt,x.bin,y.bin})
    done
done
bash "$here/../runtime/build_x90_check.sh"
cd "$W/device"
cp "$here/DEVICE.md" .
printf '%s\n' "${graphs[@]}" > graphs.txt
sha256sum DEVICE.md x90_check graphs.txt "${files[@]}" > SHA256SUMS
sha256sum -c SHA256SUMS
tar -czf "$W/x90-linear.tar.gz" DEVICE.md SHA256SUMS x90_check graphs.txt "${files[@]}"
