-- Recursive binary tree allocation and traversal benchmark.
-- Copyright (C) 2026 René Rebe <rene@exactco.de>
-- SPDX-License-Identifier: GPL-2.0-only

local floor = math.floor
local max = math.max

local function BottomUpTree(item, depth)
    if depth > 0 then
        local i = item + item
        depth = depth - 1
        return { item, BottomUpTree(i - 1, depth), BottomUpTree(i, depth) }
    else
        return { item }
    end
end

local function ItemCheck(tree)
    if tree[2] then
        return tree[1] + ItemCheck(tree[2]) - ItemCheck(tree[3])
    else
        return tree[1]
    end
end

local n = tonumber(arg and arg[1]) or 14
local mindepth = 4
local maxdepth = max(mindepth + 2, n)
local stretchdepth = maxdepth + 1

local stretchtree = BottomUpTree(0, stretchdepth)
print(string.format("stretch tree of depth %d\t check: %d", stretchdepth, ItemCheck(stretchtree)))
stretchtree = nil

local longlivedtree = BottomUpTree(0, maxdepth)

for depth = mindepth, maxdepth, 2 do
    local iterations = floor(2 ^ (maxdepth - depth + mindepth))
    local check = 0
    for i = 1, iterations do
        check = check + ItemCheck(BottomUpTree(i, depth)) + ItemCheck(BottomUpTree(-i, depth))
    end
    print(string.format("%d\t trees of depth %d\t check: %d", iterations * 2, depth, check))
end

print(string.format("long lived tree of depth %d\t check: %d", maxdepth, ItemCheck(longlivedtree)))
