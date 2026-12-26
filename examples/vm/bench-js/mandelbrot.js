// 2D Mandelbrot set escape-time benchmark.
// Copyright (C) 2026 René Rebe <rene@exactco.de>
// SPDX-License-Identifier: GPL-2.0-only

function mandelbrot(n) {
  const inv = 2.0 / n;
  let inside = 0;
  let hash = 0;
  const mod = 2147483647;

  for (let y = 0; y < n; y++) {
    const ci = y * inv - 1.0;
    let rowBits = 0;
    let bitVal = 128;
    for (let x = 0; x < n; x++) {
      const cr = x * inv - 1.5;
      let zr = 0.0;
      let zi = 0.0;
      let escaped = false;
      for (let k = 0; k < 50; k++) {
        const tr = zr * zr - zi * zi + cr;
        const ti = 2.0 * zr * zi + ci;
        zr = tr;
        zi = ti;
        if (zr * zr + zi * zi > 4.0) {
          escaped = true;
          break;
        }
      }
      if (!escaped) {
        inside++;
        rowBits += bitVal;
      }
      if (bitVal === 1) {
        hash = (hash * 131 + rowBits) % mod;
        rowBits = 0;
        bitVal = 128;
      } else {
        bitVal *= 0.5;
      }
    }
    if (bitVal !== 128) {
      hash = (hash * 131 + rowBits) % mod;
    }
  }

  return [inside, hash];
}

const rawArg = typeof scriptArgs !== "undefined" ? scriptArgs[1]
             : (typeof process !== "undefined" ? process.argv[2] : undefined);
const n = rawArg !== undefined ? parseInt(rawArg, 10) : 1000;

const res = mandelbrot(n);
console.log(`${res[0]} ${res[1]}`);
