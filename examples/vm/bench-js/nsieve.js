// Sieve of Eratosthenes Uint8Array benchmark.
// Copyright (C) 2026 René Rebe <rene@exactco.de>
// SPDX-License-Identifier: GPL-2.0-only

function pad8(v) {
  const s = String(v);
  return s.length < 8 ? " ".repeat(8 - s.length) + s : s;
}

function nsieve(m) {
  const flags = new Uint8Array(m + 1);
  let count = 0;
  for (let i = 2; i <= m; i++) {
    if (flags[i] === 0) {
      count++;
      for (let k = i + i; k <= m; k += i) {
        flags[k] = 1;
      }
    }
  }
  console.log(`Primes up to ${pad8(m)} ${pad8(count)}`);
}

const rawArg = typeof scriptArgs !== "undefined" ? scriptArgs[1]
             : (typeof process !== "undefined" ? process.argv[2] : undefined);
let n = rawArg !== undefined ? parseInt(rawArg, 10) : 7;
if (n < 2) n = 2;

const m = 10000 << n;
nsieve(m);
nsieve(m >> 1);
nsieve(m >> 2);
