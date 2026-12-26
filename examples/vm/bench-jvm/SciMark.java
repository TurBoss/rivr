// SciMark-style numeric kernel suite (SOR, Monte Carlo Pi with lambda RNG, Sparse MatMul).
// Copyright (C) 2026 René Rebe <rene@exactco.de>
// SPDX-License-Identifier: GPL-2.0-only

import java.util.function.DoubleSupplier;

public class SciMark {
    private static DoubleSupplier makeRng(int seed) {
        final long[] state = new long[] { seed };
        return () -> {
            long s = (state[0] * 16807L) % 2147483647L;
            state[0] = s;
            return s * (1.0 / 2147483647.0);
        };
    }

    private static double benchSor(int iters) {
        int rows = 100;
        int cols = 100;
        DoubleSupplier rand = makeRng(10101);
        double[][] a = new double[rows][cols];
        for (int i = 0; i < rows; i++) {
            double[] row = a[i];
            for (int j = 0; j < cols; j++) {
                row[j] = rand.getAsDouble();
            }
        }

        double omega = 1.25;
        double omegaQ = omega * 0.25;
        double oneMinusOmega = 1.0 - omega;

        for (int iter = 0; iter < iters; iter++) {
            for (int i = 1; i < rows - 1; i++) {
                double[] ai = a[i];
                double[] am = a[i - 1];
                double[] ap = a[i + 1];
                for (int j = 1; j < cols - 1; j++) {
                    ai[j] = omegaQ * (am[j] + ap[j] + ai[j - 1] + ai[j + 1]) + oneMinusOmega * ai[j];
                }
            }
        }

        double sum = 0.0;
        for (int i = 0; i < rows; i++) {
            double[] ai = a[i];
            for (int j = 0; j < cols; j++) {
                sum += ai[j];
            }
        }
        return sum / (rows * cols);
    }

    private static double benchMc(int samples) {
        DoubleSupplier rand = makeRng(113);
        int inside = 0;
        for (int i = 0; i < samples; i++) {
            double x = rand.getAsDouble();
            double y = rand.getAsDouble();
            if (x * x + y * y <= 1.0) {
                inside++;
            }
        }
        return 4.0 * inside / samples;
    }

    private static double benchSparse(int iters) {
        DoubleSupplier rand = makeRng(20202);
        int m = 1000;
        int nz = 5000;
        double[] x = new double[m];
        double[] y = new double[m];
        for (int i = 0; i < m; i++) {
            x[i] = rand.getAsDouble();
        }

        int nr = nz / m;
        int anz = nr * m;
        double[] val = new double[anz];
        int[] col = new int[anz];
        int[] row = new int[m + 1];
        row[0] = 0;
        for (int r = 0; r < m; r++) {
            int rowr = row[r];
            int step = (r + 1) / nr;
            if (step < 1) {
                step = 1;
            }
            row[r + 1] = rowr + nr;
            for (int i = 0; i < nr; i++) {
                int idx = rowr + i;
                val[idx] = rand.getAsDouble();
                col[idx] = (i * step) % m;
            }
        }

        for (int iter = 0; iter < iters; iter++) {
            for (int r = 0; r < m; r++) {
                double sum = 0.0;
                int end = row[r + 1];
                for (int i = row[r]; i < end; i++) {
                    sum += val[i] * x[col[i]];
                }
                y[r] = sum;
            }
        }

        double sum = 0.0;
        for (int i = 0; i < m; i++) {
            sum += y[i];
        }
        return sum / anz;
    }

    public static void main(String[] args) {
        int n = args.length > 0 ? Integer.parseInt(args[0]) : 200;
        double sor = benchSor(n);
        double pi = benchMc(n * 2000);
        double sp = benchSparse(n * 10);
        System.out.printf("sor=%.6f mc=%.6f sparse=%.6f total=%.6f%n", sor, pi, sp, sor + pi + sp);
    }
}
