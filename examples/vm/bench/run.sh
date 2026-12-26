#!/usr/bin/env bash
# Lua 5.1 benchmark suite runner and cross-engine verifier.
# Copyright (C) 2026 René Rebe <rene@exactco.de>
# SPDX-License-Identifier: GPL-2.0-only

set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"

RUNS="${RUNS:-3}"
BENCH_TIMEOUT="${BENCH_TIMEOUT:-120}"

LUA51_BIN="${LUA51_BIN:-/usr/bin/lua51}"
LUA55_BIN="${LUA55_BIN:-/usr/bin/lua}"
LUAJIT_BIN="${LUAJIT_BIN:-/usr/bin/luajit}"

if [ -n "${RIVR_LUAJIT:-}" ]; then
    RIVR_BIN="$RIVR_LUAJIT"
elif [ -x "build/luajit" ]; then
    RIVR_BIN="build/luajit"
elif [ -x "$REPO_ROOT/build/luajit" ]; then
    RIVR_BIN="$REPO_ROOT/build/luajit"
else
    RIVR_BIN="build/luajit"
fi

DEFAULT_BENCHES=(
    spectralnorm
    nbody
    fannkuchredux
    mandelbrot
    nsieve
    binarytrees
    scimark
    richards
)

if [ "$#" -gt 0 ]; then
    BENCHES=("$@")
else
    BENCHES=("${DEFAULT_BENCHES[@]}")
fi

ENGINE_NAMES=(lua51 lua5.5 luajit rivr)
ENGINE_BINS=("$LUA51_BIN" "$LUA55_BIN" "$LUAJIT_BIN" "$RIVR_BIN")
ENGINE_AVAIL=(0 0 0 0)

for idx in 0 1 2 3; do
    bin="${ENGINE_BINS[$idx]}"
    if [ -x "$bin" ]; then
        ENGINE_AVAIL[$idx]=1
    fi
done

REF_IDX=-1
for idx in 0 1 2 3; do
    if [ "${ENGINE_AVAIL[$idx]}" -eq 1 ]; then
        REF_IDX=$idx
        break
    fi
done

if [ "$REF_IDX" -lt 0 ]; then
    echo "error: no Lua engines found" >&2
    exit 1
fi

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/rivr-lua-bench.XXXXXX")"
trap 'rm -rf "$TMP_DIR"' EXIT
DIAG_LOG="$TMP_DIR/diagnostics.log"
: >"$DIAG_LOG"

echo "Lua 5.1 Benchmark Suite (best of $RUNS runs, times in ms)"
for idx in 0 1 2 3; do
    name="${ENGINE_NAMES[$idx]}"
    bin="${ENGINE_BINS[$idx]}"
    if [ "${ENGINE_AVAIL[$idx]}" -eq 1 ]; then
        if ver="$("$bin" -v 2>&1)" && [ -n "$ver" ]; then
            ver="$(printf '%s\n' "$ver" | head -n 1)"
            printf "  %-7s %s (%s)\n" "$name:" "$bin" "$ver"
        else
            printf "  %-7s %s\n" "$name:" "$bin"
        fi
    else
        printf "  %-7s %s (not found, skipped)\n" "$name:" "$bin"
    fi
done
echo

if [ "${ENGINE_AVAIL[3]}" -eq 1 ]; then
    RATIO_LABEL="rivr"
    RATIO_IDX=3
else
    RATIO_LABEL="luajit"
    RATIO_IDX=2
fi

printf "%-15s %10s %10s %10s %10s  %9s %9s %9s  %s\n" \
    "Benchmark" "lua51" "lua5.5" "luajit" "rivr" \
    "vs lua51" "vs lua5.5" "vs luajit" "Check"
printf "%-15s %10s %10s %10s %10s  %9s %9s %9s  %s\n" \
    "---------------" "----------" "----------" "----------" "----------" \
    "---------" "---------" "---------" "--------"

fmt_ms() {
    awk -v ns="$1" 'BEGIN { printf "%.1f", ns / 1000000.0 }'
}

fmt_ratio() {
    awk -v base="$1" -v target="$2" 'BEGIN {
        if (base <= 0 || target <= 0) { printf "-"; exit }
        printf "%.2fx", base / target
    }'
}

run_engine() {
    local bin="$1"
    local script="$2"
    local out_file="$3"
    local err_file="$4"
    local best_ns=-1
    local r t0 t1 dt rc

    for ((r = 1; r <= RUNS; r++)); do
        t0="$(date +%s%N)"
        timeout "$BENCH_TIMEOUT" "$bin" "$script" >"$out_file" 2>"$err_file"
        rc=$?
        t1="$(date +%s%N)"
        if [ "$rc" -ne 0 ]; then
            echo "ERR:$rc"
            return 1
        fi
        dt=$((t1 - t0))
        if [ "$best_ns" -lt 0 ] || [ "$dt" -lt "$best_ns" ]; then
            best_ns=$dt
        fi
    done
    echo "$best_ns"
    return 0
}

TOTAL_BENCHES=${#BENCHES[@]}
LOGSUM=(0 0 0 0)
COUNTS=(0 0 0 0)
FAILURES=0

for bench in "${BENCHES[@]}"; do
    script="$SCRIPT_DIR/${bench}.lua"
    if [ ! -f "$script" ]; then
        echo "error: missing benchmark script $script" >>"$DIAG_LOG"
        FAILURES=$((FAILURES + 1))
        continue
    fi

    TIMES=(-1 -1 -1 -1)
    CELLS=("-" "-" "-" "-")
    STATUS="ok"
    ref_out="$TMP_DIR/${bench}.ref.out"
    ref_ready=0

    for idx in 0 1 2 3; do
        if [ "${ENGINE_AVAIL[$idx]}" -ne 1 ]; then
            continue
        fi
        out_file="$TMP_DIR/${bench}.${idx}.out"
        err_file="$TMP_DIR/${bench}.${idx}.err"
        res="$(run_engine "${ENGINE_BINS[$idx]}" "$script" "$out_file" "$err_file")"
        if [ $? -ne 0 ]; then
            CELLS[$idx]="FAIL"
            STATUS="FAIL(${ENGINE_NAMES[$idx]})"
            FAILURES=$((FAILURES + 1))
            {
                echo "[${bench} / ${ENGINE_NAMES[$idx]}] exit failure ($res)"
                [ -s "$err_file" ] && head -n 3 "$err_file"
            } >>"$DIAG_LOG"
            continue
        fi

        TIMES[$idx]="$res"
        CELLS[$idx]="$(fmt_ms "$res")"

        if [ "$idx" -eq "$REF_IDX" ]; then
            cp "$out_file" "$ref_out"
            ref_ready=1
            LOGSUM[$idx]="$(awk -v s="${LOGSUM[$idx]}" -v ns="$res" 'BEGIN { printf "%.12f", s + log(ns > 0 ? ns : 1) }')"
            COUNTS[$idx]=$((COUNTS[$idx] + 1))
        elif [ "$ref_ready" -eq 1 ]; then
            if cmp -s "$ref_out" "$out_file"; then
                LOGSUM[$idx]="$(awk -v s="${LOGSUM[$idx]}" -v ns="$res" 'BEGIN { printf "%.12f", s + log(ns > 0 ? ns : 1) }')"
                COUNTS[$idx]=$((COUNTS[$idx] + 1))
            else
                STATUS="MISMATCH(${ENGINE_NAMES[$idx]})"
                FAILURES=$((FAILURES + 1))
                {
                    echo "[${bench}] stdout mismatch: ${ENGINE_NAMES[$REF_IDX]} vs ${ENGINE_NAMES[$idx]}"
                    diff -u "$ref_out" "$out_file" | head -n 12 || true
                } >>"$DIAG_LOG"
            fi
        fi
    done

    t_tgt="${TIMES[$RATIO_IDX]}"
    r0="-"; r1="-"; r2="-"
    if [ "$t_tgt" -gt 0 ]; then
        [ "${TIMES[0]}" -gt 0 ] && r0="$(fmt_ratio "${TIMES[0]}" "$t_tgt")"
        [ "${TIMES[1]}" -gt 0 ] && r1="$(fmt_ratio "${TIMES[1]}" "$t_tgt")"
        [ "${TIMES[2]}" -gt 0 ] && r2="$(fmt_ratio "${TIMES[2]}" "$t_tgt")"
    fi

    printf "%-15s %10s %10s %10s %10s  %9s %9s %9s  %s\n" \
        "$bench" "${CELLS[0]}" "${CELLS[1]}" "${CELLS[2]}" "${CELLS[3]}" \
        "$r0" "$r1" "$r2" "$STATUS"
done

printf "%-15s %10s %10s %10s %10s  %9s %9s %9s  %s\n" \
    "---------------" "----------" "----------" "----------" "----------" \
    "---------" "---------" "---------" "--------"

GEOMS=(-1 -1 -1 -1)
GCELLS=("-" "-" "-" "-")
for idx in 0 1 2 3; do
    if [ "${COUNTS[$idx]}" -eq "$TOTAL_BENCHES" ] && [ "$TOTAL_BENCHES" -gt 0 ]; then
        GEOMS[$idx]="$(awk -v s="${LOGSUM[$idx]}" -v n="${COUNTS[$idx]}" 'BEGIN { printf "%.0f", exp(s / n) }')"
        GCELLS[$idx]="$(fmt_ms "${GEOMS[$idx]}")"
    elif [ "${ENGINE_AVAIL[$idx]}" -eq 1 ]; then
        GCELLS[$idx]="${COUNTS[$idx]}/${TOTAL_BENCHES} ok"
    fi
done

g_tgt="${GEOMS[$RATIO_IDX]}"
gr0="-"; gr1="-"; gr2="-"
if [ "$g_tgt" -gt 0 ]; then
    [ "${GEOMS[0]}" -gt 0 ] && gr0="$(fmt_ratio "${GEOMS[0]}" "$g_tgt")"
    [ "${GEOMS[1]}" -gt 0 ] && gr1="$(fmt_ratio "${GEOMS[1]}" "$g_tgt")"
    [ "${GEOMS[2]}" -gt 0 ] && gr2="$(fmt_ratio "${GEOMS[2]}" "$g_tgt")"
fi

printf "%-15s %10s %10s %10s %10s  %9s %9s %9s  %s\n" \
    "geomean" "${GCELLS[0]}" "${GCELLS[1]}" "${GCELLS[2]}" "${GCELLS[3]}" \
    "$gr0" "$gr1" "$gr2" "(ratios: $RATIO_LABEL)"

if [ -s "$DIAG_LOG" ]; then
    echo >&2
    echo "Diagnostics:" >&2
    cat "$DIAG_LOG" >&2
fi

exit $((FAILURES > 0 ? 1 : 0))
