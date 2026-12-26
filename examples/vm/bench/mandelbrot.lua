-- 2D Mandelbrot set escape-time benchmark.
-- Copyright (C) 2026 René Rebe <rene@exactco.de>
-- SPDX-License-Identifier: GPL-2.0-only

local function mandelbrot(n)
    local inv = 2.0 / n
    local inside = 0
    local hash = 0
    local mod = 2147483647

    for y = 0, n - 1 do
        local ci = y * inv - 1.0
        local row_bits = 0
        local bit_val = 128
        for x = 0, n - 1 do
            local cr = x * inv - 1.5
            local zr, zi = 0.0, 0.0
            local escaped = false
            for _ = 1, 50 do
                local tr = zr * zr - zi * zi + cr
                local ti = 2.0 * zr * zi + ci
                zr, zi = tr, ti
                if zr * zr + zi * zi > 4.0 then
                    escaped = true
                    break
                end
            end
            if not escaped then
                inside = inside + 1
                row_bits = row_bits + bit_val
            end
            if bit_val == 1 then
                hash = (hash * 131 + row_bits) % mod
                row_bits = 0
                bit_val = 128
            else
                bit_val = bit_val * 0.5
            end
        end
        if bit_val ~= 128 then
            hash = (hash * 131 + row_bits) % mod
        end
    end

    return inside, hash
end

local n = tonumber(arg and arg[1]) or 1000
local inside, hash = mandelbrot(n)
print(string.format("%d %d", inside, hash))
