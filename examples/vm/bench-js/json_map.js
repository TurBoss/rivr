// ES6 JSON, Map, Set, destructuring, template literal & array pipeline benchmark.
// Copyright (C) 2026 René Rebe <rene@exactco.de>
// SPDX-License-Identifier: GPL-2.0-only

function makeRecord(id) {
  const tag = (id % 5 === 0) ? "alpha" : (id % 3 === 0 ? "beta" : "gamma");
  return {
    id,
    tag,
    score: (id * 37 + 13) % 1000,
    active: (id & 1) === 0,
    meta: { group: id % 16, weight: (id % 7) + 1 },
  };
}

function runBatch(count, rounds) {
  let checksum = 0;
  for (let r = 0; r < rounds; r++) {
    const items = [];
    for (let i = 0; i < count; i++) {
      items.push(makeRecord(r * count + i));
    }
    const text = JSON.stringify({ round: r, items });
    const parsed = JSON.parse(text);
    const { round, items: decoded } = parsed;

    const byGroup = new Map();
    const seenTags = new Set();
    for (const rec of decoded) {
      const { id, tag, score, active, meta: { group, weight } } = rec;
      seenTags.add(tag);
      if (active) {
        const key = `${tag}:${group}`;
        byGroup.set(key, (byGroup.get(key) ?? 0) + score * weight + (id & 7));
      }
    }

    let mapSum = 0;
    for (const [k, v] of byGroup) {
      mapSum += v + k.length;
    }

    const filtered = decoded
      .filter(({ active, score }) => active && score >= 250)
      .map(({ score, meta }) => score + meta.weight * 3)
      .reduce((acc, v) => acc + v, 0);

    checksum = (checksum * 31 + round + seenTags.size * 17 + mapSum + filtered) % 1000000007;
  }
  return checksum;
}

const rawArg = typeof scriptArgs !== "undefined" ? scriptArgs[1]
             : (typeof process !== "undefined" ? process.argv[2] : undefined);
const n = rawArg !== undefined ? parseInt(rawArg, 10) : 40;

console.log(`checksum=${runBatch(120, n)}`);
