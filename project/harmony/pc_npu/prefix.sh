# Sourced by the device build and host replay with the same reference asset.
if [[ -n "${X90_PREFIX_PATH:-}" ]]; then
    test "$(stat -Lc %s "$X90_PREFIX_PATH")" = 263248
    cat > "$OUT/prefix.S" <<EOF
.section .rodata
.balign 64
.global x90_prefix
.hidden x90_prefix
x90_prefix:
.incbin "$(realpath "$X90_PREFIX_PATH")"
.section .note.GNU-stack,"",%progbits
EOF
    extra+=(-DKIRIN_X90_PREFIX "$OUT/prefix.S")
fi
