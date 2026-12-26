// Martin Richards OO task scheduler benchmark.
// Copyright (C) 2026 René Rebe <rene@exactco.de>
// SPDX-License-Identifier: GPL-2.0-only

public class Richards {
    private static final int COUNT = 1000;
    private static final int EXPECTED_QUEUE_COUNT = 2322;
    private static final int EXPECTED_HOLD_COUNT = 928;

    private static final int ID_IDLE = 1;
    private static final int ID_WORKER = 2;
    private static final int ID_HANDLER_A = 3;
    private static final int ID_HANDLER_B = 4;
    private static final int ID_DEVICE_A = 5;
    private static final int ID_DEVICE_B = 6;
    private static final int NUMBER_OF_IDS = 7;

    private static final int KIND_DEVICE = 0;
    private static final int KIND_WORK = 1;
    private static final int DATA_SIZE = 4;

    private static final int STATE_RUNNING = 0;
    private static final int STATE_RUNNABLE = 1;
    private static final int STATE_SUSPENDED = 2;
    private static final int STATE_HELD = 4;
    private static final int STATE_SUSPENDED_RUNNABLE = STATE_SUSPENDED | STATE_RUNNABLE;

    static final class Packet {
        Packet link;
        int id;
        int kind;
        int a1;
        int[] a2 = new int[DATA_SIZE];

        Packet(Packet link, int id, int kind) {
            this.link = link;
            this.id = id;
            this.kind = kind;
        }

        Packet addTo(Packet queue) {
            this.link = null;
            if (queue == null) {
                return this;
            }
            Packet next = queue;
            while (next.link != null) {
                next = next.link;
            }
            next.link = this;
            return queue;
        }
    }

    static abstract class Task {
        final Scheduler scheduler;

        Task(Scheduler scheduler) {
            this.scheduler = scheduler;
        }

        abstract TaskControlBlock run(Packet pkt);
    }

    static final class IdleTask extends Task {
        int v1;
        int count;

        IdleTask(Scheduler scheduler, int v1, int count) {
            super(scheduler);
            this.v1 = v1;
            this.count = count;
        }

        @Override
        TaskControlBlock run(Packet pkt) {
            count--;
            if (count == 0) {
                return scheduler.holdCurrent();
            }
            if ((v1 & 1) == 0) {
                v1 = v1 >> 1;
                return scheduler.release(ID_DEVICE_A);
            } else {
                v1 = (v1 >> 1) ^ 0xD008;
                return scheduler.release(ID_DEVICE_B);
            }
        }
    }

    static final class DeviceTask extends Task {
        Packet v1;

        DeviceTask(Scheduler scheduler) {
            super(scheduler);
        }

        @Override
        TaskControlBlock run(Packet pkt) {
            if (pkt == null) {
                if (v1 == null) {
                    return scheduler.suspendCurrent();
                }
                Packet v = v1;
                v1 = null;
                return scheduler.queue(v);
            }
            v1 = pkt;
            return scheduler.holdCurrent();
        }
    }

    static final class WorkerTask extends Task {
        int v1;
        int v2;

        WorkerTask(Scheduler scheduler, int v1, int v2) {
            super(scheduler);
            this.v1 = v1;
            this.v2 = v2;
        }

        @Override
        TaskControlBlock run(Packet pkt) {
            if (pkt == null) {
                return scheduler.suspendCurrent();
            }
            if (v1 == ID_HANDLER_A) {
                v1 = ID_HANDLER_B;
            } else {
                v1 = ID_HANDLER_A;
            }
            pkt.id = v1;
            pkt.a1 = 0;
            for (int i = 0; i < DATA_SIZE; i++) {
                v2++;
                if (v2 > 26) {
                    v2 = 1;
                }
                pkt.a2[i] = v2;
            }
            return scheduler.queue(pkt);
        }
    }

    static final class HandlerTask extends Task {
        Packet v1;
        Packet v2;

        HandlerTask(Scheduler scheduler) {
            super(scheduler);
        }

        @Override
        TaskControlBlock run(Packet pkt) {
            if (pkt != null) {
                if (pkt.kind == KIND_WORK) {
                    v1 = pkt.addTo(v1);
                } else {
                    v2 = pkt.addTo(v2);
                }
            }
            if (v1 != null) {
                int count = v1.a1;
                if (count < DATA_SIZE) {
                    if (v2 != null) {
                        Packet v = v2;
                        v2 = v2.link;
                        v.a1 = v1.a2[count];
                        v1.a1 = count + 1;
                        return scheduler.queue(v);
                    }
                } else {
                    Packet v = v1;
                    v1 = v1.link;
                    return scheduler.queue(v);
                }
            }
            return scheduler.suspendCurrent();
        }
    }

    static final class TaskControlBlock {
        TaskControlBlock link;
        int id;
        int priority;
        Packet queue;
        Task task;
        int state;

        TaskControlBlock(TaskControlBlock link, int id, int priority, Packet queue, Task task) {
            this.link = link;
            this.id = id;
            this.priority = priority;
            this.queue = queue;
            this.task = task;
            this.state = queue == null ? STATE_SUSPENDED : STATE_SUSPENDED_RUNNABLE;
        }

        void setRunning() {
            state = STATE_RUNNING;
        }

        void markAsNotHeld() {
            state &= ~STATE_HELD;
        }

        void markAsHeld() {
            state |= STATE_HELD;
        }

        boolean isHeldOrSuspended() {
            return (state & STATE_HELD) != 0 || state == STATE_SUSPENDED;
        }

        void markAsSuspended() {
            state |= STATE_SUSPENDED;
        }

        void markAsRunnable() {
            state |= STATE_RUNNABLE;
        }

        TaskControlBlock run() {
            Packet pkt = null;
            if (state == STATE_SUSPENDED_RUNNABLE) {
                pkt = queue;
                queue = pkt.link;
                state = queue == null ? STATE_RUNNING : STATE_RUNNABLE;
            }
            return task.run(pkt);
        }

        TaskControlBlock checkPriorityAdd(TaskControlBlock current, Packet pkt) {
            if (queue == null) {
                queue = pkt;
                markAsRunnable();
                if (priority > current.priority) {
                    return this;
                }
            } else {
                queue = pkt.addTo(queue);
            }
            return current;
        }
    }

    static final class Scheduler {
        int queueCount;
        int holdCount;
        TaskControlBlock[] blocks = new TaskControlBlock[NUMBER_OF_IDS];
        TaskControlBlock list;
        TaskControlBlock currentTcb;
        int currentId;

        void addTask(int id, int priority, Packet queue, Task task) {
            currentTcb = new TaskControlBlock(list, id, priority, queue, task);
            list = currentTcb;
            blocks[id] = currentTcb;
        }

        void addRunningTask(int id, int priority, Packet queue, Task task) {
            addTask(id, priority, queue, task);
            currentTcb.setRunning();
        }

        void addIdleTask(int id, int priority, Packet queue, int count) {
            addRunningTask(id, priority, queue, new IdleTask(this, 1, count));
        }

        void addWorkerTask(int id, int priority, Packet queue) {
            addTask(id, priority, queue, new WorkerTask(this, ID_HANDLER_A, 0));
        }

        void addHandlerTask(int id, int priority, Packet queue) {
            addTask(id, priority, queue, new HandlerTask(this));
        }

        void addDeviceTask(int id, int priority, Packet queue) {
            addTask(id, priority, queue, new DeviceTask(this));
        }

        void schedule() {
            currentTcb = list;
            while (currentTcb != null) {
                if (currentTcb.isHeldOrSuspended()) {
                    currentTcb = currentTcb.link;
                } else {
                    currentId = currentTcb.id;
                    currentTcb = currentTcb.run();
                }
            }
        }

        TaskControlBlock release(int id) {
            TaskControlBlock tcb = blocks[id];
            if (tcb == null) {
                return null;
            }
            tcb.markAsNotHeld();
            if (tcb.priority > currentTcb.priority) {
                return tcb;
            }
            return currentTcb;
        }

        TaskControlBlock holdCurrent() {
            holdCount++;
            currentTcb.markAsHeld();
            return currentTcb.link;
        }

        TaskControlBlock suspendCurrent() {
            currentTcb.markAsSuspended();
            return currentTcb;
        }

        TaskControlBlock queue(Packet pkt) {
            TaskControlBlock t = blocks[pkt.id];
            if (t == null) {
                return null;
            }
            queueCount++;
            pkt.link = null;
            pkt.id = currentId;
            return t.checkPriorityAdd(currentTcb, pkt);
        }
    }

    private static Scheduler runOnce() {
        Scheduler scheduler = new Scheduler();
        scheduler.addIdleTask(ID_IDLE, 0, null, COUNT);

        Packet queue = new Packet(null, ID_WORKER, KIND_WORK);
        queue = new Packet(queue, ID_WORKER, KIND_WORK);
        scheduler.addWorkerTask(ID_WORKER, 1000, queue);

        queue = new Packet(null, ID_DEVICE_A, KIND_DEVICE);
        queue = new Packet(queue, ID_DEVICE_A, KIND_DEVICE);
        queue = new Packet(queue, ID_DEVICE_A, KIND_DEVICE);
        scheduler.addHandlerTask(ID_HANDLER_A, 2000, queue);

        queue = new Packet(null, ID_DEVICE_B, KIND_DEVICE);
        queue = new Packet(queue, ID_DEVICE_B, KIND_DEVICE);
        queue = new Packet(queue, ID_DEVICE_B, KIND_DEVICE);
        scheduler.addHandlerTask(ID_HANDLER_B, 3000, queue);

        scheduler.addDeviceTask(ID_DEVICE_A, 4000, null);
        scheduler.addDeviceTask(ID_DEVICE_B, 5000, null);

        scheduler.schedule();

        if (scheduler.queueCount != EXPECTED_QUEUE_COUNT || scheduler.holdCount != EXPECTED_HOLD_COUNT) {
            throw new RuntimeException("bad counts: queue=" + scheduler.queueCount + " hold=" + scheduler.holdCount);
        }
        return scheduler;
    }

    public static void main(String[] args) {
        int n = args.length > 0 ? Integer.parseInt(args[0]) : 100;
        int totalQueue = 0;
        int totalHold = 0;
        for (int i = 0; i < n; i++) {
            Scheduler s = runOnce();
            totalQueue += s.queueCount;
            totalHold += s.holdCount;
        }
        System.out.println("queue=" + totalQueue + " hold=" + totalHold);
    }
}
