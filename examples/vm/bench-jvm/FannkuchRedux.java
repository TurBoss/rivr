// Fannkuch-redux pancake-flip permutation benchmark.
// Copyright (C) 2026 René Rebe <rene@exactco.de>
// SPDX-License-Identifier: GPL-2.0-only

public class FannkuchRedux {
    private static int[] fannkuch(int n) {
        int[] p = new int[n];
        int[] q = new int[n];
        int[] s = new int[n];
        for (int i = 0; i < n; i++) {
            p[i] = i;
            q[i] = i;
            s[i] = i;
        }

        int sign = 1;
        int maxFlips = 0;
        int sum = 0;

        while (true) {
            int q1 = p[0];
            if (q1 != 0) {
                for (int i = 1; i < n; i++) {
                    q[i] = p[i];
                }
                int flips = 1;
                while (true) {
                    int qq = q[q1];
                    if (qq == 0) {
                        sum += sign * flips;
                        if (flips > maxFlips) {
                            maxFlips = flips;
                        }
                        break;
                    }
                    q[q1] = q1;
                    if (q1 >= 3) {
                        int i = 1;
                        int j = q1 - 1;
                        do {
                            int t = q[i];
                            q[i] = q[j];
                            q[j] = t;
                            i++;
                            j--;
                        } while (i < j);
                    }
                    q1 = qq;
                    flips++;
                }
            }

            if (sign == 1) {
                int t = p[0];
                p[0] = p[1];
                p[1] = t;
                sign = -1;
            } else {
                int t = p[1];
                p[1] = p[2];
                p[2] = t;
                sign = 1;
                for (int i = 2; ; i++) {
                    int sx = s[i];
                    if (sx != 0) {
                        s[i] = sx - 1;
                        break;
                    }
                    if (i == n - 1) {
                        return new int[] { sum, maxFlips };
                    }
                    s[i] = i;
                    int first = p[0];
                    for (int j = 0; j <= i; j++) {
                        p[j] = p[j + 1];
                    }
                    p[i + 1] = first;
                }
            }
        }
    }

    public static void main(String[] args) {
        int n = args.length > 0 ? Integer.parseInt(args[0]) : 9;
        int[] res = fannkuch(n);
        System.out.printf("%d%nPfannkuchen(%d) = %d%n", res[0], n, res[1]);
    }
}
