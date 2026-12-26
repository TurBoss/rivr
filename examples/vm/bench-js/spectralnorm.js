// Spectral norm eigenvalue iteration benchmark.
// Copyright (C) 2026 René Rebe <rene@exactco.de>
// SPDX-License-Identifier: GPL-2.0-only

function A(i, j) {
  const ij = i + j;
  return 1.0 / (ij * (ij + 1) * 0.5 + i + 1);
}

function Av(x, y, n) {
  for (let i = 0; i < n; i++) {
    let sum = 0.0;
    for (let j = 0; j < n; j++) {
      sum += A(i, j) * x[j];
    }
    y[i] = sum;
  }
}

function Atv(x, y, n) {
  for (let i = 0; i < n; i++) {
    let sum = 0.0;
    for (let j = 0; j < n; j++) {
      sum += A(j, i) * x[j];
    }
    y[i] = sum;
  }
}

function AtAv(x, y, t, n) {
  Av(x, t, n);
  Atv(t, y, n);
}

const rawArg = typeof scriptArgs !== "undefined" ? scriptArgs[1]
             : (typeof process !== "undefined" ? process.argv[2] : undefined);
const n = rawArg !== undefined ? parseInt(rawArg, 10) : 500;

const u = new Float64Array(n);
const v = new Float64Array(n);
const t = new Float64Array(n);
u.fill(1.0);

for (let i = 0; i < 10; i++) {
  AtAv(u, v, t, n);
  AtAv(v, u, t, n);
}

let vBv = 0.0;
let vv = 0.0;
for (let i = 0; i < n; i++) {
  const ui = u[i];
  const vi = v[i];
  vBv += ui * vi;
  vv += vi * vi;
}

console.log(Math.sqrt(vBv / vv).toFixed(9));
