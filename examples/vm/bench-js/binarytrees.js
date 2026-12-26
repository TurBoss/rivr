// Recursive binary tree allocation and traversal benchmark.
// Copyright (C) 2026 René Rebe <rene@exactco.de>
// SPDX-License-Identifier: GPL-2.0-only

class TreeNode {
  constructor(left, right) {
    this.left = left;
    this.right = right;
  }
}

function bottomUpTree(depth) {
  if (depth > 0) {
    return new TreeNode(bottomUpTree(depth - 1), bottomUpTree(depth - 1));
  }
  return new TreeNode(null, null);
}

function itemCheck(node) {
  if (node.left === null) {
    return 1;
  }
  return 1 + itemCheck(node.left) + itemCheck(node.right);
}

const rawArg = typeof scriptArgs !== "undefined" ? scriptArgs[1]
             : (typeof process !== "undefined" ? process.argv[2] : undefined);
const n = rawArg !== undefined ? parseInt(rawArg, 10) : 14;

const minDepth = 4;
const maxDepth = Math.max(minDepth + 2, n);
const stretchDepth = maxDepth + 1;

let stretchTree = bottomUpTree(stretchDepth);
console.log(`stretch tree of depth ${stretchDepth}\t check: ${itemCheck(stretchTree)}`);
stretchTree = null;

const longLivedTree = bottomUpTree(maxDepth);

for (let depth = minDepth; depth <= maxDepth; depth += 2) {
  const iterations = 1 << (maxDepth - depth + minDepth);
  let check = 0;
  for (let i = 1; i <= iterations; i++) {
    check += itemCheck(bottomUpTree(depth));
  }
  console.log(`${iterations}\t trees of depth ${depth}\t check: ${check}`);
}

console.log(`long lived tree of depth ${maxDepth}\t check: ${itemCheck(longLivedTree)}`);
