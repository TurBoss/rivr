-- Martin Richards OO task scheduler benchmark.
-- Copyright (C) 2026 René Rebe <rene@exactco.de>
-- SPDX-License-Identifier: GPL-2.0-only

local COUNT = 1000
local EXPECTED_QUEUE_COUNT = 2322
local EXPECTED_HOLD_COUNT = 928

local ID_IDLE = 1
local ID_WORKER = 2
local ID_HANDLER_A = 3
local ID_HANDLER_B = 4
local ID_DEVICE_A = 5
local ID_DEVICE_B = 6

local KIND_DEVICE = 0
local KIND_WORK = 1
local DATA_SIZE = 4

local STATE_RUNNING = 0
local STATE_RUNNABLE = 1
local STATE_SUSPENDED = 2
local STATE_HELD = 4
local STATE_SUSPENDED_RUNNABLE = STATE_SUSPENDED + STATE_RUNNABLE

local Packet = {}
Packet.__index = Packet

function Packet.new(link, id, kind)
    return setmetatable({
        link = link,
        id = id,
        kind = kind,
        a1 = 0,
        a2 = { 0, 0, 0, 0 },
    }, Packet)
end

function Packet:addTo(queue)
    self.link = nil
    if not queue then
        return self
    end
    local next_pkt = queue
    while next_pkt.link do
        next_pkt = next_pkt.link
    end
    next_pkt.link = self
    return queue
end

local TaskControlBlock = {}
TaskControlBlock.__index = TaskControlBlock

function TaskControlBlock.new(link, id, priority, queue, task)
    local state = queue and STATE_SUSPENDED_RUNNABLE or STATE_SUSPENDED
    return setmetatable({
        link = link,
        id = id,
        priority = priority,
        queue = queue,
        task = task,
        state = state,
    }, TaskControlBlock)
end

function TaskControlBlock:setRunning()
    self.state = STATE_RUNNING
end

function TaskControlBlock:markAsNotHeld()
    if self.state >= STATE_HELD then
        self.state = self.state - STATE_HELD
    end
end

function TaskControlBlock:markAsHeld()
    if self.state < STATE_HELD then
        self.state = self.state + STATE_HELD
    end
end

function TaskControlBlock:isHeldOrSuspended()
    return self.state >= STATE_HELD or self.state == STATE_SUSPENDED
end

function TaskControlBlock:markAsSuspended()
    if self.state == STATE_RUNNING or self.state == STATE_RUNNABLE or self.state == STATE_HELD or self.state == STATE_HELD + STATE_RUNNABLE then
        self.state = self.state + STATE_SUSPENDED
    end
end

function TaskControlBlock:markAsRunnable()
    if (self.state % 2) == 0 then
        self.state = self.state + STATE_RUNNABLE
    end
end

function TaskControlBlock:run()
    local pkt
    if self.state == STATE_SUSPENDED_RUNNABLE then
        pkt = self.queue
        self.queue = pkt.link
        if not self.queue then
            self.state = STATE_RUNNING
        else
            self.state = STATE_RUNNABLE
        end
    end
    return self.task:run(pkt)
end

function TaskControlBlock:checkPriorityAdd(task, pkt)
    if not self.queue then
        self.queue = pkt
        self:markAsRunnable()
        if self.priority > task.priority then
            return self
        end
    else
        self.queue = pkt:addTo(self.queue)
    end
    return task
end

local IdleTask = {}
IdleTask.__index = IdleTask

function IdleTask.new(scheduler, v1, count)
    return setmetatable({
        scheduler = scheduler,
        v1 = v1,
        count = count,
    }, IdleTask)
end

function IdleTask:run()
    self.count = self.count - 1
    if self.count == 0 then
        return self.scheduler:holdCurrent()
    end
    if (self.v1 % 2) == 0 then
        self.v1 = self.v1 / 2
        return self.scheduler:release(ID_DEVICE_A)
    else
        local half = (self.v1 - 1) / 2
        -- XOR with 0xD008 = 53256 (bit-exact in 16 bits)
        local a, b, res, bit = half, 53256, 0, 1
        while a > 0 or b > 0 do
            local ra = a % 2
            local rb = b % 2
            if ra ~= rb then
                res = res + bit
            end
            a = (a - ra) / 2
            b = (b - rb) / 2
            bit = bit * 2
        end
        self.v1 = res
        return self.scheduler:release(ID_DEVICE_B)
    end
end

local DeviceTask = {}
DeviceTask.__index = DeviceTask

function DeviceTask.new(scheduler)
    return setmetatable({
        scheduler = scheduler,
        v1 = nil,
    }, DeviceTask)
end

function DeviceTask:run(pkt)
    if not pkt then
        if not self.v1 then
            return self.scheduler:suspendCurrent()
        end
        local v = self.v1
        self.v1 = nil
        return self.scheduler:queue(v)
    else
        self.v1 = pkt
        return self.scheduler:holdCurrent()
    end
end

local WorkerTask = {}
WorkerTask.__index = WorkerTask

function WorkerTask.new(scheduler, v1, v2)
    return setmetatable({
        scheduler = scheduler,
        v1 = v1,
        v2 = v2,
    }, WorkerTask)
end

function WorkerTask:run(pkt)
    if not pkt then
        return self.scheduler:suspendCurrent()
    end
    if self.v1 == ID_HANDLER_A then
        self.v1 = ID_HANDLER_B
    else
        self.v1 = ID_HANDLER_A
    end
    pkt.id = self.v1
    pkt.a1 = 0
    for i = 1, DATA_SIZE do
        self.v2 = self.v2 + 1
        if self.v2 > 26 then
            self.v2 = 1
        end
        pkt.a2[i] = self.v2
    end
    return self.scheduler:queue(pkt)
end

local HandlerTask = {}
HandlerTask.__index = HandlerTask

function HandlerTask.new(scheduler)
    return setmetatable({
        scheduler = scheduler,
        v1 = nil,
        v2 = nil,
    }, HandlerTask)
end

function HandlerTask:run(pkt)
    if pkt then
        if pkt.kind == KIND_WORK then
            self.v1 = pkt:addTo(self.v1)
        else
            self.v2 = pkt:addTo(self.v2)
        end
    end
    if self.v1 then
        local count = self.v1.a1
        if count < DATA_SIZE then
            if self.v2 then
                local v = self.v2
                self.v2 = self.v2.link
                v.a1 = self.v1.a2[count + 1]
                self.v1.a1 = count + 1
                return self.scheduler:queue(v)
            end
        else
            local v = self.v1
            self.v1 = self.v1.link
            return self.scheduler:queue(v)
        end
    end
    return self.scheduler:suspendCurrent()
end

local Scheduler = {}
Scheduler.__index = Scheduler

function Scheduler.new()
    return setmetatable({
        queueCount = 0,
        holdCount = 0,
        blocks = {},
        list = nil,
        currentTcb = nil,
        currentId = nil,
    }, Scheduler)
end

function Scheduler:addTask(id, priority, queue, task)
    self.currentTcb = TaskControlBlock.new(self.list, id, priority, queue, task)
    self.list = self.currentTcb
    self.blocks[id] = self.currentTcb
end

function Scheduler:addRunningTask(id, priority, queue, task)
    self:addTask(id, priority, queue, task)
    self.currentTcb:setRunning()
end

function Scheduler:addIdleTask(id, priority, queue, count)
    self:addRunningTask(id, priority, queue, IdleTask.new(self, 1, count))
end

function Scheduler:addWorkerTask(id, priority, queue)
    self:addTask(id, priority, queue, WorkerTask.new(self, ID_HANDLER_A, 0))
end

function Scheduler:addHandlerTask(id, priority, queue)
    self:addTask(id, priority, queue, HandlerTask.new(self))
end

function Scheduler:addDeviceTask(id, priority, queue)
    self:addTask(id, priority, queue, DeviceTask.new(self))
end

function Scheduler:schedule()
    self.currentTcb = self.list
    while self.currentTcb do
        if self.currentTcb:isHeldOrSuspended() then
            self.currentTcb = self.currentTcb.link
        else
            self.currentId = self.currentTcb.id
            self.currentTcb = self.currentTcb:run()
        end
    end
end

function Scheduler:release(id)
    local tcb = self.blocks[id]
    if not tcb then
        return tcb
    end
    tcb:markAsNotHeld()
    if tcb.priority > self.currentTcb.priority then
        return tcb
    else
        return self.currentTcb
    end
end

function Scheduler:holdCurrent()
    self.holdCount = self.holdCount + 1
    self.currentTcb:markAsHeld()
    return self.currentTcb.link
end

function Scheduler:suspendCurrent()
    self.currentTcb:markAsSuspended()
    return self.currentTcb
end

function Scheduler:queue(pkt)
    local t = self.blocks[pkt.id]
    if not t then
        return t
    end
    self.queueCount = self.queueCount + 1
    pkt.link = nil
    pkt.id = self.currentId
    return t:checkPriorityAdd(self.currentTcb, pkt)
end

local function run_richards()
    local scheduler = Scheduler.new()
    scheduler:addIdleTask(ID_IDLE, 0, nil, COUNT)

    local queue = Packet.new(nil, ID_WORKER, KIND_WORK)
    queue = Packet.new(queue, ID_WORKER, KIND_WORK)
    scheduler:addWorkerTask(ID_WORKER, 1000, queue)

    queue = Packet.new(nil, ID_DEVICE_A, KIND_DEVICE)
    queue = Packet.new(queue, ID_DEVICE_A, KIND_DEVICE)
    queue = Packet.new(queue, ID_DEVICE_A, KIND_DEVICE)
    scheduler:addHandlerTask(ID_HANDLER_A, 2000, queue)

    queue = Packet.new(nil, ID_DEVICE_B, KIND_DEVICE)
    queue = Packet.new(queue, ID_DEVICE_B, KIND_DEVICE)
    queue = Packet.new(queue, ID_DEVICE_B, KIND_DEVICE)
    scheduler:addHandlerTask(ID_HANDLER_B, 3000, queue)

    scheduler:addDeviceTask(ID_DEVICE_A, 4000, nil)
    scheduler:addDeviceTask(ID_DEVICE_B, 5000, nil)

    scheduler:schedule()

    if scheduler.queueCount ~= EXPECTED_QUEUE_COUNT or scheduler.holdCount ~= EXPECTED_HOLD_COUNT then
        error(string.format("bad counts: queue=%d hold=%d", scheduler.queueCount, scheduler.holdCount))
    end
    return scheduler.queueCount, scheduler.holdCount
end

local n = tonumber(arg and arg[1]) or 100
local totalQueue, totalHold = 0, 0
for _ = 1, n do
    local q, h = run_richards()
    totalQueue = totalQueue + q
    totalHold = totalHold + h
end
print(string.format("queue=%d hold=%d", totalQueue, totalHold))
