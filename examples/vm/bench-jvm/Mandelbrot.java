// 2D Mandelbrot set escape-time benchmark.
// Copyright (C) 2026 René Rebe <rene@exactco.de>
// SPDX-License-Identifier: GPL-2.0-only

public class Mandelbrot {
    public static void main(String[] args) {
        int n = args.length > 0 ? Integer.parseInt(args[0]) : 1000;
        double inv = 2.0 / n;
        int inside = 0;
        long hash = 0;
        final long mod = 2147483647L;

        for (int y = 0; y < n; y++) {
            double ci = y * inv - 1.0;
            int rowBits = 0;
            int bitVal = 128;
            for (int x = 0; x < n; x++) {
                double cr = x * inv - 1.5;
                double zr = 0.0;
                double zi = 0.0;
                boolean escaped = false;
                for (int k = 0; k < 50; k++) {
                    double tr = zr * zr - zi * zi + cr;
                    double ti = 2.0 * zr * zi + ci;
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
                if (bitVal == 1) {
                    hash = (hash * 131L + rowBits) % mod;
                    rowBits = 0;
                    bitVal = 128;
                } else {
                    bitVal >>= 1;
                }
            }
            if (bitVal != 128) {
                hash = (hash * 131L + rowBits) % mod;
            }
        }

        System.out.printf("%d %d%n", inside, hash);
    }
}
