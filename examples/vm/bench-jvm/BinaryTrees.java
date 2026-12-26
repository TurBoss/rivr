// Recursive binary tree allocation and traversal benchmark.
// Copyright (C) 2026 René Rebe <rene@exactco.de>
// SPDX-License-Identifier: GPL-2.0-only

public class BinaryTrees {
    static final class TreeNode {
        TreeNode left;
        TreeNode right;
        int item;

        TreeNode(int item) {
            this.item = item;
        }

        TreeNode(TreeNode left, TreeNode right, int item) {
            this.left = left;
            this.right = right;
            this.item = item;
        }

        static TreeNode bottomUpTree(int item, int depth) {
            if (depth > 0) {
                int i = item + item;
                int d = depth - 1;
                return new TreeNode(bottomUpTree(i - 1, d), bottomUpTree(i, d), item);
            }
            return new TreeNode(item);
        }

        int itemCheck() {
            if (left == null) {
                return item;
            }
            return item + left.itemCheck() - right.itemCheck();
        }
    }

    public static void main(String[] args) {
        int n = args.length > 0 ? Integer.parseInt(args[0]) : 14;
        int minDepth = 4;
        int maxDepth = Math.max(minDepth + 2, n);
        int stretchDepth = maxDepth + 1;

        TreeNode stretchTree = TreeNode.bottomUpTree(0, stretchDepth);
        System.out.printf("stretch tree of depth %d\t check: %d%n", stretchDepth, stretchTree.itemCheck());
        stretchTree = null;

        TreeNode longLivedTree = TreeNode.bottomUpTree(0, maxDepth);

        for (int depth = minDepth; depth <= maxDepth; depth += 2) {
            int iterations = 1 << (maxDepth - depth + minDepth);
            int check = 0;
            for (int i = 1; i <= iterations; i++) {
                check += TreeNode.bottomUpTree(i, depth).itemCheck();
                check += TreeNode.bottomUpTree(-i, depth).itemCheck();
            }
            System.out.printf("%d\t trees of depth %d\t check: %d%n", iterations * 2, depth, check);
        }

        System.out.printf("long lived tree of depth %d\t check: %d%n", maxDepth, longLivedTree.itemCheck());
    }
}
