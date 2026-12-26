-- Sieve of Eratosthenes boolean-table benchmark.
-- Copyright (C) 2026 René Rebe <rene@exactco.de>
-- SPDX-License-Identifier: GPL-2.0-only

local floor = math.floor

local function nsieve(m)
    local flags = {}
    for i = 2, m do
        flags[i] = true
    end
    local count = 0
    for i = 2, m do
        if flags[i] then
            count = count + 1
            for k = i + i, m, i do
                flags[k] = false
            end
        end
    end
    print(string.format("Primes up to %8d %8d", m, count))
end

local n = tonumber(arg and arg[1]) or 7
if n < 2 then
    n = 2
end

local m = floor(10000 * (2 ^ n))
nsieve(m)
nsieve(floor(m / 2))
nsieve(floor(m / 4))
