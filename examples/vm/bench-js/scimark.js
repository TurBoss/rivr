// SciMark-style numeric kernel suite (SOR, Monte Carlo Pi, Sparse MatMul).
// Copyright (C) 2026 René Rebe <rene@exactco.de>
// SPDX-License-Identifier: GPL-2.0-only

function makeRng(seed) {
  let s = seed;
  return () => {
    s = (s * 16807) % 2147483647;
    return s * (1.0 / 2147483647.0);
  };
}

function benchSor(iters) {
  const rows = 100;
  const cols = 100;
  const rand = makeRng(10101);
  const a = new Array(rows);
  for (let i = 0; i < rows; i++) {
    const row = new Float64Array(cols);
    for (let j = 0; j < cols; j++) {
      row[j] = rand();
    }
    a[i] = row;
  }

  const omega = 1.25;
  const omegaQ = omega * 0.25;
  const oneMinusOmega = 1.0 - omega;
  const colsM1 = cols - 1;

  for (let it = 0; it < iters; it++) {
    for (let i = 1; i < rows - 1; i++) {
      const ai = a[i];
      const am = a[i - 1];
      const ap = a[i + 1];
      for (let j = 1; j < colsM1; j++) {
        ai[j] = omegaQ * (am[j] + ap[j] + ai[j - 1] + ai[j + 1]) + oneMinusOmega * ai[j];
      }
    }
  }

  let sum = 0.0;
  for (let i = 0; i < rows; i++) {
    const ai = a[i];
    for (let j = 0; j < cols; j++) {
      sum += ai[j];
    }
  }
  return sum / (rows * cols);
}

function benchMc(samples) {
  const rand = makeRng(113);
  let inside = 0;
  for (let i = 0; i < samples; i++) {
    const x = rand();
    const y = rand();
    if (x * x + y * y <= 1.0) {
      inside++;
    }
  }
  return (4.0 * inside) / samples;
}

function benchSparse(iters) {
  const rand = makeRng(20202);
  const m = 1000;
  const nz = 5000;
  const x = new Float64Array(m);
  const y = new Float64Array(m);
  for (let i = 0; i < m; i++) {
    x[i] = rand();
    y[i] = 0.0;
  }

  const nr = Math.floor(nz / m);
  const anz = nr * m;
  const val = new Float64Array(anz);
  const col = new Int32Array(anz);
  const row = new Int32Array(m + 1);
  row[0] = 0;
  for (let r = 0; r < m; r++) {
    const rowr = row[r];
    let step = Math.floor((r + 1) / nr);
    if (step < 1) step = 1;
    row[r + 1] = rowr + nr;
    for (let i = 0; i < nr; i++) {
      const idx = rowr + i;
      val[idx] = rand();
      col[idx] = (i * step) % m;
    }
  }

  for (let it = 0; it < iters; it++) {
    for (let r = 0; r < m; r++) {
      let sum = 0.0;
      const start = row[r];
      const end = row[r + 1];
      for (let i = start; i < end; i++) {
        sum += val[i] * x[col[i]];
      }
      y[r] = sum;
    }
  }

  let sum = 0.0;
  for (let i = 0; i < m; i++) {
    sum += y[i];
  }
  return sum / anz;
}

const rawArg = typeof scriptArgs !== "undefined" ? scriptArgs[1]
             : (typeof process !== "undefined" ? process.argv[2] : undefined);
const n = rawArg !== undefined ? parseInt(rawArg, 10) : 200;

const sor = benchSor(n);
const pi = benchMc(n * 2000);
const sp = benchSparse(n * 10);
console.log(`sor=${sor.toFixed(6)} mc=${pi.toFixed(6)} sparse=${sp.toFixed(6)} total=${(sor + pi + sp).toFixed(6)}`);
