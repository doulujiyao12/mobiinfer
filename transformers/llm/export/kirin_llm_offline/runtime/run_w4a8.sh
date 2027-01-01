#!/system/bin/sh
# From the extracted device directory: sh run.sh image mtp 16 2048
set -eu
cd "$(dirname "$0")"
input=${1:-text}
mode=${2:-mtp}
limit=${3:-16}
budget=${4:-2048}
case "$input" in
    text|image) input="$input.ids" ;;
    *.ids) ;;
    *) echo 'Usage: sh run.sh text|image|file.ids greedy|block|mtp|mtp1|lookup tokens MiB' >&2; exit 2 ;;
esac
case "$mode" in greedy|block|mtp|mtp1|lookup) ;; *) echo "Unknown mode $mode" >&2; exit 2 ;; esac
stem=$(basename "$input" .ids).$mode
if ! ./x90_check . --w4a8 "$input" "$limit" "$budget" "$mode" > "$stem.out" 2> "$stem.log"; then
    cat "$stem.log" >&2
    exit 1
fi
./x90_check . --decode "$stem.out"
tail -n 1 "$stem.log" >&2
