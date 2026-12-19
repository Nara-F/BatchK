"""Open-loop replay. All timestamps and budgets are integer microseconds."""
from collections import deque
import math
import random
import time


def arrivals(count, seed, burst):
    rng = random.Random(seed)
    # 3000/s on average, bursts of eight every 8/3000 s.
    group = 8 if burst else 1
    return [(i//group)*group*1000//3 + rng.randrange(50) for i in range(count)]


def p99(values):
    return sorted(values)[math.ceil(.99*len(values))-1]


def plan(policy, pending, now, budget, backlog):
    """Return online count, offline count, and optional wake time."""
    n = len(pending)
    if policy == 'single':
        return (1,0,None) if n else (0,int(backlog),None)
    if policy == 'fixed':
        if n and not backlog and n<32 and now < pending[0][0]+400:
            return 0,0,pending[0][0]+400
        online = min(n,32)
        return online, 32-online if backlog else 0, None
    if policy != 'edf':
        raise ValueError('unknown policy')
    # Equal relative deadlines make FIFO the EDF order. Reserve service
    # time for the oldest request before admitting background work.
    if not n:
        return 0,8 if backlog else 0,None
    slack = pending[0][0]+budget-now
    limit = 32 if slack>=800 else 8 if slack>=500 else 1
    online = min(n,32)
    return online, max(0,limit-online) if backlog else 0,None


def clock_us():
    return time.perf_counter_ns()//1000


def sleep_us(us):
    time.sleep(us/1e6)


def replay(trace, policy, budget, backlog, execute, clock=clock_us, sleep=sleep_us):
    if not trace or trace[0]<0 or any(a>b for a,b in zip(trace,trace[1:])):
        raise ValueError('expected sorted nonnegative arrivals')
    pending = deque()
    received = completed = late = offline = batches = 0
    latency, lag, queue, batching = [], [], [], []
    copy = compute = 0
    start = clock()
    end = trace[-1]+333
    while completed < len(trace) or (backlog and clock()-start < end):
        now = clock()-start
        while received<len(trace) and trace[received]<=now:
            at = trace[received]
            pending.append((at,now))
            lag.append(now-at)
            received += 1
        on, off, wake = plan(policy,pending,now,budget,backlog and now<end)
        if not on+off:
            if received<len(trace):
                wake = min(wake,trace[received]) if wake is not None else trace[received]
            if wake is None:
                break
            sleep(max(0,wake-now))
            continue
        chosen = [pending.popleft() for _ in range(on)]
        moved, ran = execute(completed,on,offline,off)
        finish = clock()-start
        copy += moved
        compute += ran
        batches += 1
        if finish<=end:
            offline += off
        for at,seen in chosen:
            wait = now-seen
            hold = min(wait,max(0,chosen[0][0]+400-seen)) if policy=='fixed' and not backlog else 0
            queue.append(wait-hold)
            batching.append(hold)
            latency.append(finish-at)
            late += finish-at>budget
        completed += on
    assert received==completed==len(trace)
    return dict(policy=policy, arrivals=received, success=completed-late, timeout=late,
                rejected=0, dropped=0, unfinished=0, failure_rate=late/received,
                online_p99_us=p99(latency), lag_p99_us=p99(lag), queue_p99_us=p99(queue),
                batching_p99_us=p99(batching), copy_us=copy, execution_us=compute,
                batches=batches, window_us=end, offline=offline, offline_qps=offline*1e6/end,
                violation=late/received>.01 or p99(latency)>budget)


def main():
    import argparse
    import json
    from gpu import cp, data, backend
    parser = argparse.ArgumentParser()
    parser.add_argument('--budget-us', type=int)
    parser.add_argument('--round', type=int, default=0)
    args = parser.parse_args()
    db, queries = data(100000,128,8192)
    search = backend('cublas',db,10,100000)
    sync = cp.cuda.runtime.deviceSynchronize

    def execute(first,on,background,off):
        t = clock_us()
        rows = [i%4096 for i in range(first,first+on)]
        rows.extend(4096+i%4096 for i in range(background,background+off))
        q = cp.asarray(queries[rows])
        sync()
        ready = clock_us()
        d,i = search(q)
        sync()
        done = clock_us()
        cp.asnumpy(d)
        cp.asnumpy(i)
        return ready-t+clock_us()-done, done-ready

    for b in range(1,33):
        execute(0,b,0,0)
    if args.budget_us is None:
        result = replay(sorted(arrivals(10000,41,False)), 'single', 10**12, False, execute)
        print(json.dumps(dict(calibration=result,budget_us=2*result['online_p99_us'])))
        return
    if args.budget_us<=0:
        parser.error('positive budget required')
    for scene in ('steady','burst','mixed'):
        trace = sorted(arrivals(10000,2701,scene=='burst'))
        policies = ['single','fixed','edf']
        for j in range(3):
            policy = policies[(j+args.round)%3]
            result = replay(trace,policy,args.budget_us,scene=='mixed',execute)
            print(json.dumps(dict(scene=scene,round=args.round,budget_us=args.budget_us,**result)),flush=True)


if __name__ == '__main__':
    main()
