// Core Java collections, enum, sorting, strings, exceptions, and lambdas benchmark.
// Copyright (C) 2026 René Rebe <rene@exactco.de>
// SPDX-License-Identifier: GPL-2.0-only

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.Set;
import java.util.function.IntBinaryOperator;
import java.util.function.IntUnaryOperator;

public class CollectionsBench {
    enum Category {
        ALPHA,
        BETA,
        GAMMA,
        DELTA
    }

    private static int safeDiv(int a, int b) {
        try {
            return a / b;
        } catch (ArithmeticException e) {
            return -1;
        }
    }

    private static int safeParse(String s) {
        int res = 0;
        try {
            res = Integer.parseInt(s);
        } catch (NumberFormatException e) {
            res = 7;
        } finally {
            res += 1;
        }
        return res;
    }

    public static void main(String[] args) {
        int n = args.length > 0 ? Integer.parseInt(args[0]) : 50000;
        Random rng = new Random(42L);
        Category[] cats = Category.values();

        // 1. ArrayList + enhanced for-loop + capturing Java 8 lambdas
        int scale = 3;
        IntUnaryOperator transform = x -> (x * scale + 7) & 0xFFFF;
        IntBinaryOperator combine = (a, b) -> a + b;

        List<Integer> list = new ArrayList<>(n);
        int[] raw = new int[n];
        for (int i = 0; i < n; i++) {
            int v = transform.applyAsInt(rng.nextInt(10000));
            list.add(v);
            raw[i] = v;
        }
        long listSum = 0;
        for (Integer v : list) {
            listSum += v;
        }

        // 2. Arrays.sort + Arrays.copyOf + Arrays.equals
        int[] sorted = Arrays.copyOf(raw, n);
        Arrays.sort(sorted);
        int[] copy2 = Arrays.copyOf(sorted, n);
        long sortCheck = (long) sorted[0] + sorted[n / 2] + sorted[n - 1] + (Arrays.equals(sorted, copy2) ? 1 : 0);

        // 3. HashMap with String keys (order-independent sums)
        int mapN = n / 5;
        Map<String, Integer> map = new HashMap<>(mapN);
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < mapN; i++) {
            sb.setLength(0);
            sb.append(cats[i & 3].name()).append('_').append(i & 4095);
            String key = sb.toString();
            int prev = map.getOrDefault(key, 0);
            map.put(key, combine.applyAsInt(prev, (i & 31) + 1));
        }
        long mapValSum = 0;
        for (Integer v : map.values()) {
            mapValSum += v;
        }
        long mapKeyLenSum = 0;
        for (String k : map.keySet()) {
            mapKeyLenSum += k.length();
        }
        int removed = 0;
        for (int i = 0; i < 100; i++) {
            String key = cats[i & 3].name() + "_" + i;
            if (map.containsKey(key)) {
                map.remove(key);
                removed++;
            }
        }

        // 4. HashSet deduplication (order-independent sum)
        Set<Integer> set = new HashSet<>();
        for (int i = 0; i < n; i++) {
            set.add(raw[i] & 2047);
        }
        long setSum = 0;
        for (Integer v : set) {
            setSum += v;
        }

        // 5. String ops, Enum, Class metadata, try/catch/finally
        String sample = "  alpha,beta,gamma,delta  ".trim().toUpperCase().replace(',', ':');
        String[] parts = sample.split(":");
        long misc = parts.length + (sample.startsWith("ALPHA") ? 10 : 0) + (sample.endsWith("DELTA") ? 20 : 0);
        misc += cats[2].ordinal() + cats[3].compareTo(cats[1]);
        misc += safeDiv(10, 0) + safeDiv(20, 4) + safeParse("not-a-num") + safeParse("12");
        misc += CollectionsBench.class.getSimpleName().length();

        long checksum = listSum + sortCheck + mapValSum + mapKeyLenSum + setSum + removed + misc;
        int totalSize = list.size() + map.size() + set.size();
        System.out.printf("checksum=%d size=%d%n", checksum, totalSize);
    }
}
