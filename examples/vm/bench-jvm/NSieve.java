// Sieve of Eratosthenes boolean-table benchmark.
// Copyright (C) 2026 René Rebe <rene@exactco.de>
// SPDX-License-Identifier: GPL-2.0-only

import java.util.Arrays;

public class NSieve {
    private static void nsieve(int m) {
        boolean[] flags = new boolean[m + 1];
        Arrays.fill(flags, true);
        int count = 0;
        for (int i = 2; i <= m; i++) {
            if (flags[i]) {
                count++;
                for (int k = i + i; k <= m; k += i) {
                    flags[k] = false;
                }
            }
        }
        System.out.printf("Primes up to %8d %8d%n", m, count);
    }

    public static void main(String[] args) {
        int n = args.length > 0 ? Integer.parseInt(args[0]) : 7;
        if (n < 2) {
            n = 2;
        }
        int m = 10000 << n;
        nsieve(m);
        nsieve(m >> 1);
        nsieve(m >> 2);
    }
}
