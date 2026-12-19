from replay import arrivals, plan, replay, p99

assert p99(range(1,101)) == 99
assert plan('fixed',[(0,0)],10,500,False)==(0,0,400)
assert plan('edf',[(0,0)],450,500,True)==(1,0,None)
assert plan('edf',[(0,0)],10,810,True)==(1,31,None)
assert plan("edf",[(0,0)],560,1216,True)==(1,7,None)
for policy in ('single','fixed','edf'):
    for backlog in (True,False):
        now = [0]
        def advance(us):
            now[0] += us
        def execute(first,on,background,off):
            assert 1<=on+off<=32
            advance(100+10*(on+off))
            return 10,90+10*(on+off)
        result = replay(sorted(arrivals(101,3,True)),policy,500,backlog,
                        execute,lambda:now[0],advance)
        assert result['success']+result['timeout']==101
        assert (result['offline']>0)==backlog
        assert result['violation']==(result['timeout']>1)
r = replay([0,0,0],'single',150,False,execute,lambda:now[0],advance)
assert r['timeout']==2 and r['online_p99_us']==330
print('PASS: replay accounting, deadlines and batching')
