-- SciMark-style numeric kernel suite (SOR, Monte Carlo Pi, Sparse MatMul).
-- Copyright (C) 2026 René Rebe <rene@exactco.de>
-- SPDX-License-Identifier: GPL-2.0-only

local floor = math.floor

local function make_rng(seed)
    local s = seed
    return function()
        s = (s * 16807) % 2147483647
        return s * (1.0 / 2147483647.0)
    end
end

local function bench_sor(iters)
    local rows, cols = 100, 100
    local rand = make_rng(10101)
    local a = {}
    for i = 1, rows do
        local row = {}
        for j = 1, cols do
            row[j] = rand()
        end
        a[i] = row
    end

    local omega = 1.25
    local omega_q = omega * 0.25
    local one_minus_omega = 1.0 - omega

    for _ = 1, iters do
        for i = 2, rows - 1 do
            local ai = a[i]
            local am = a[i - 1]
            local ap = a[i + 1]
            for j = 2, cols - 1 do
                ai[j] = omega_q * (am[j] + ap[j] + ai[j - 1] + ai[j + 1]) + one_minus_omega * ai[j]
            end
        end
    end

    local sum = 0.0
    for i = 1, rows do
        local ai = a[i]
        for j = 1, cols do
            sum = sum + ai[j]
        end
    end
    return sum / (rows * cols)
end

local function bench_mc(samples)
    local rand = make_rng(113)
    local inside = 0
    for _ = 1, samples do
        local x = rand()
        local y = rand()
        if x * x + y * y <= 1.0 then
            inside = inside + 1
        end
    end
    return 4.0 * inside / samples
end

local function bench_sparse(iters)
    local rand = make_rng(20202)
    local m = 1000
    local nz = 5000
    local x, y = {}, {}
    for i = 1, m do
        x[i] = rand()
        y[i] = 0.0
    end

    local val, col, row = {}, {}, {}
    local nr = floor(nz / m)
    local anz = nr * m
    row[1] = 1
    for r = 1, m do
        local rowr = row[r]
        local step = floor(r / nr)
        if step < 1 then
            step = 1
        end
        row[r + 1] = rowr + nr
        for i = 0, nr - 1 do
            local idx = rowr + i
            val[idx] = rand()
            col[idx] = ((i * step) % m) + 1
        end
    end

    for _ = 1, iters do
        for r = 1, m do
            local sum = 0.0
            for i = row[r], row[r + 1] - 1 do
                sum = sum + val[i] * x[col[i]]
            end
            y[r] = sum
        end
    end

    local sum = 0.0
    for i = 1, m do
        sum = sum + y[i]
    end
    return sum / anz
end

local n = tonumber(arg and arg[1]) or 200
local sor = bench_sor(n)
local pi = bench_mc(n * 2000)
local sp = bench_sparse(n * 10)
print(string.format("sor=%.6f mc=%.6f sparse=%.6f total=%.6f", sor, pi, sp, sor + pi + sp))
