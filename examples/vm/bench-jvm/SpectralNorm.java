// Spectral norm eigenvalue iteration benchmark.
// Copyright (C) 2026 René Rebe <rene@exactco.de>
// SPDX-License-Identifier: GPL-2.0-only

public class SpectralNorm {
    private static double evalA(int i, int j) {
        int ij = i + j;
        return 1.0 / (ij * (ij + 1) / 2 + i + 1);
    }

    private static void multiplyAv(int n, double[] v, double[] av) {
        for (int i = 0; i < n; i++) {
            double sum = 0.0;
            for (int j = 0; j < n; j++) {
                sum += evalA(i, j) * v[j];
            }
            av[i] = sum;
        }
    }

    private static void multiplyAtv(int n, double[] v, double[] atv) {
        for (int i = 0; i < n; i++) {
            double sum = 0.0;
            for (int j = 0; j < n; j++) {
                sum += evalA(j, i) * v[j];
            }
            atv[i] = sum;
        }
    }

    private static void multiplyAtAv(int n, double[] v, double[] atAv, double[] tmp) {
        multiplyAv(n, v, tmp);
        multiplyAtv(n, tmp, atAv);
    }

    public static void main(String[] args) {
        int n = args.length > 0 ? Integer.parseInt(args[0]) : 500;
        double[] u = new double[n];
        double[] v = new double[n];
        double[] tmp = new double[n];
        for (int i = 0; i < n; i++) {
            u[i] = 1.0;
        }
        for (int i = 0; i < 10; i++) {
            multiplyAtAv(n, u, v, tmp);
            multiplyAtAv(n, v, u, tmp);
        }
        double vBv = 0.0;
        double vv = 0.0;
        for (int i = 0; i < n; i++) {
            double ui = u[i];
            double vi = v[i];
            vBv += ui * vi;
            vv += vi * vi;
        }
        System.out.printf("%.9f%n", Math.sqrt(vBv / vv));
    }
}
