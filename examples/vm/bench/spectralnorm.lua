-- Spectral norm eigenvalue iteration benchmark.
-- Copyright (C) 2026 René Rebe <rene@exactco.de>
-- SPDX-License-Identifier: GPL-2.0-only

local sqrt = math.sqrt

local function A(i, j)
    local ij = i + j - 2
    return 1.0 / (ij * (ij + 1) * 0.5 + i)
end

local function Av(x, y, n)
    for i = 1, n do
        local sum = 0.0
        for j = 1, n do
            sum = sum + A(i, j) * x[j]
        end
        y[i] = sum
    end
end

local function Atv(x, y, n)
    for i = 1, n do
        local sum = 0.0
        for j = 1, n do
            sum = sum + A(j, i) * x[j]
        end
        y[i] = sum
    end
end

local function AtAv(x, y, t, n)
    Av(x, t, n)
    Atv(t, y, n)
end

local n = tonumber(arg and arg[1]) or 500
local u, v, t = {}, {}, {}
for i = 1, n do
    u[i] = 1.0
    v[i] = 0.0
    t[i] = 0.0
end

for _ = 1, 10 do
    AtAv(u, v, t, n)
    AtAv(v, u, t, n)
end

local vBv, vv = 0.0, 0.0
for i = 1, n do
    local ui, vi = u[i], v[i]
    vBv = vBv + ui * vi
    vv = vv + vi * vi
end

print(string.format("%.9f", sqrt(vBv / vv)))
