// Fannkuch-redux pancake-flip permutation benchmark.
// Copyright (C) 2026 René Rebe <rene@exactco.de>
// SPDX-License-Identifier: GPL-2.0-only

function fannkuch(n) {
  const p = new Int32Array(n);
  const q = new Int32Array(n);
  const s = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    p[i] = i;
    q[i] = i;
    s[i] = i;
  }

  let sign = 1;
  let maxflips = 0;
  let sum = 0;

  while (true) {
    let q1 = p[0];
    if (q1 !== 0) {
      for (let i = 1; i < n; i++) {
        q[i] = p[i];
      }
      let flips = 1;
      while (true) {
        const qq = q[q1];
        if (qq === 0) {
          sum += sign * flips;
          if (flips > maxflips) {
            maxflips = flips;
          }
          break;
        }
        q[q1] = q1;
        if (q1 >= 3) {
          let i = 1;
          let j = q1 - 1;
          do {
            const tmp = q[i];
            q[i] = q[j];
            q[j] = tmp;
            i++;
            j--;
          } while (i < j);
        }
        q1 = qq;
        flips++;
      }
    }

    if (sign === 1) {
      const tmp = p[0];
      p[0] = p[1];
      p[1] = tmp;
      sign = -1;
    } else {
      const tmp = p[1];
      p[1] = p[2];
      p[2] = tmp;
      sign = 1;
      let i = 2;
      while (true) {
        const sx = s[i];
        if (sx !== 0) {
          s[i] = sx - 1;
          break;
        }
        if (i === n - 1) {
          return [sum, maxflips];
        }
        s[i] = i;
        const t = p[0];
        for (let j = 0; j <= i; j++) {
          p[j] = p[j + 1];
        }
        p[i + 1] = t;
        i++;
      }
    }
  }
}

const rawArg = typeof scriptArgs !== "undefined" ? scriptArgs[1]
             : (typeof process !== "undefined" ? process.argv[2] : undefined);
const n = rawArg !== undefined ? parseInt(rawArg, 10) : 9;

const res = fannkuch(n);
console.log(`${res[0]}\nPfannkuchen(${n}) = ${res[1]}`);
