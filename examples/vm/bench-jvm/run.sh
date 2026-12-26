#!/usr/bin/env bash
# Standard Java benchmark suite runner: OpenJDK HotSpot vs rivr JVM.
# Copyright (C) 2026 René Rebe <rene@exactco.de>
# SPDX-License-Identifier: GPL-2.0-only

set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"

RUNS="${RUNS:-3}"
BENCH_TIMEOUT="${BENCH_TIMEOUT:-120}"

JAVAC_BIN="${JAVAC:-/opt/java/bin/javac}"
JAVA_BIN="${JAVA:-/opt/java/bin/java}"

if [ -n "${RIVR_JVM:-}" ]; then
    RIVR_BIN="$RIVR_JVM"
elif [ -x "build/jvm" ]; then
    RIVR_BIN="build/jvm"
elif [ -x "$REPO_ROOT/build/jvm" ]; then
    RIVR_BIN="$REPO_ROOT/build/jvm"
else
    RIVR_BIN="build/jvm"
fi

DEFAULT_BENCHES=(
    SpectralNorm
    NBody
    FannkuchRedux
    Mandelbrot
    NSieve
    BinaryTrees
    Richards
    SciMark
    CollectionsBench
)

if [ "$#" -gt 0 ]; then
    BENCHES=("$@")
else
    BENCHES=("${DEFAULT_BENCHES[@]}")
fi

if [ ! -x "$JAVAC_BIN" ]; then
    echo "error: javac not found at $JAVAC_BIN (set JAVAC=...)" >&2
    exit 1
fi

CLASS_DIR="$REPO_ROOT/tmp/jvm-classes"
OUT_DIR="$REPO_ROOT/tmp/jvm-bench-out.$$"
mkdir -p "$CLASS_DIR" "$OUT_DIR"
trap 'rm -rf "$OUT_DIR"' EXIT
DIAG_LOG="$OUT_DIR/diagnostics.log"
: >"$DIAG_LOG"

rm -f "$CLASS_DIR"/*.class
JAVA_FILES=()
for b in "${BENCHES[@]}"; do
    f="$SCRIPT_DIR/${b}.java"
    if [ ! -f "$f" ]; then
        echo "error: missing benchmark source $f" >&2
        exit 1
    fi
    JAVA_FILES+=("$f")
done

if ! "$JAVAC_BIN" -d "$CLASS_DIR" "${JAVA_FILES[@]}"; then
    echo "error: javac compilation failed" >&2
    exit 1
fi

ENGINE_NAMES=(java rivr)
ENGINE_BINS=("$JAVA_BIN" "$RIVR_BIN")
ENGINE_AVAIL=(0 0)

for idx in 0 1; do
    if [ -x "${ENGINE_BINS[$idx]}" ]; then
        ENGINE_AVAIL[$idx]=1
    fi
done

if [ "${ENGINE_AVAIL[0]}" -eq 0 ] && [ "${ENGINE_AVAIL[1]}" -eq 0 ]; then
    echo "error: neither java nor rivr jvm found" >&2
    exit 1
fi

echo "Java Benchmark Suite (best of $RUNS runs, times in ms)"
if [ "${ENGINE_AVAIL[0]}" -eq 1 ]; then
    ver="$("$JAVA_BIN" -version 2>&1 | head -n 1)"
    printf "  %-7s %s (%s)\n" "java:" "$JAVA_BIN" "$ver"
else
    printf "  %-7s %s (not found, skipped)\n" "java:" "$JAVA_BIN"
fi
if [ "${ENGINE_AVAIL[1]}" -eq 1 ]; then
    printf "  %-7s %s\n" "rivr:" "$RIVR_BIN"
else
    printf "  %-7s %s (not found, skipped)\n" "rivr:" "$RIVR_BIN"
fi
echo

printf "%-16s %11s %11s  %9s  %s\n" \
    "Benchmark" "java" "rivr" "vs java" "Check"
printf "%-16s %11s %11s  %9s  %s\n" \
    "----------------" "-----------" "-----------" "---------" "--------"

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
    local cls="$2"
    local out_file="$3"
    local err_file="$4"
    local best_ns=-1
    local r t0 t1 dt rc

    for ((r = 1; r <= RUNS; r++)); do
        t0="$(date +%s%N)"
        timeout "$BENCH_TIMEOUT" "$bin" -cp "$CLASS_DIR" "$cls" >"$out_file" 2>"$err_file"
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
LOGSUM=(0 0)
COUNTS=(0 0)
FAILURES=0

for bench in "${BENCHES[@]}"; do
    TIMES=(-1 -1)
    CELLS=("-" "-")
    STATUS="ok"
    ref_out="$OUT_DIR/${bench}.ref.out"
    ref_ready=0

    for idx in 0 1; do
        if [ "${ENGINE_AVAIL[$idx]}" -ne 1 ]; then
            continue
        fi
        out_file="$OUT_DIR/${bench}.${idx}.out"
        err_file="$OUT_DIR/${bench}.${idx}.err"
        res="$(run_engine "${ENGINE_BINS[$idx]}" "$bench" "$out_file" "$err_file")"
        if [ $? -ne 0 ]; then
            CELLS[$idx]="FAIL"
            STATUS="FAIL(${ENGINE_NAMES[$idx]})"
            FAILURES=$((FAILURES + 1))
            {
                echo "[${bench} / ${ENGINE_NAMES[$idx]}] exit failure ($res)"
                [ -s "$err_file" ] && head -n 5 "$err_file"
            } >>"$DIAG_LOG"
            continue
        fi

        TIMES[$idx]="$res"
        CELLS[$idx]="$(fmt_ms "$res")"

        if [ "$ref_ready" -eq 0 ]; then
            cp "$out_file" "$ref_out"
            ref_ready=1
            LOGSUM[$idx]="$(awk -v s="${LOGSUM[$idx]}" -v ns="$res" 'BEGIN { printf "%.12f", s + log(ns > 0 ? ns : 1) }')"
            COUNTS[$idx]=$((COUNTS[$idx] + 1))
        else
            if cmp -s "$ref_out" "$out_file"; then
                LOGSUM[$idx]="$(awk -v s="${LOGSUM[$idx]}" -v ns="$res" 'BEGIN { printf "%.12f", s + log(ns > 0 ? ns : 1) }')"
                COUNTS[$idx]=$((COUNTS[$idx] + 1))
            else
                STATUS="MISMATCH"
                FAILURES=$((FAILURES + 1))
                {
                    echo "[${bench}] stdout mismatch: java vs rivr"
                    diff -u "$ref_out" "$out_file" | head -n 12 || true
                } >>"$DIAG_LOG"
            fi
        fi
    done

    ratio="-"
    if [ "${TIMES[0]}" -gt 0 ] && [ "${TIMES[1]}" -gt 0 ]; then
        ratio="$(fmt_ratio "${TIMES[0]}" "${TIMES[1]}")"
    fi

    printf "%-16s %11s %11s  %9s  %s\n" \
        "$bench" "${CELLS[0]}" "${CELLS[1]}" "$ratio" "$STATUS"
done

printf "%-16s %11s %11s  %9s  %s\n" \
    "----------------" "-----------" "-----------" "---------" "--------"

GEOMS=(-1 -1)
GCELLS=("-" "-")
for idx in 0 1; do
    if [ "${COUNTS[$idx]}" -eq "$TOTAL_BENCHES" ] && [ "$TOTAL_BENCHES" -gt 0 ]; then
        GEOMS[$idx]="$(awk -v s="${LOGSUM[$idx]}" -v n="${COUNTS[$idx]}" 'BEGIN { printf "%.0f", exp(s / n) }')"
        GCELLS[$idx]="$(fmt_ms "${GEOMS[$idx]}")"
    elif [ "${ENGINE_AVAIL[$idx]}" -eq 1 ]; then
        GCELLS[$idx]="${COUNTS[$idx]}/${TOTAL_BENCHES} ok"
    fi
done

gratio="-"
if [ "${GEOMS[0]}" -gt 0 ] && [ "${GEOMS[1]}" -gt 0 ]; then
    gratio="$(fmt_ratio "${GEOMS[0]}" "${GEOMS[1]}")"
fi

printf "%-16s %11s %11s  %9s  %s\n" \
    "geomean" "${GCELLS[0]}" "${GCELLS[1]}" "$gratio" "(ratios: rivr)"

if [ -s "$DIAG_LOG" ]; then
    echo >&2
    echo "Diagnostics:" >&2
    cat "$DIAG_LOG" >&2
fi

exit $((FAILURES > 0 ? 1 : 0))
