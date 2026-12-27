"""python compare.py TAG A B (first download the run, see README): paired exam comparison from the training judge's scores, with and without crashed paintings."""
import json,random,sys
from collections import defaultdict
t,a0,b0=sys.argv[1:4]
A,B=[json.load(open(f"out/runs/{t}/exam-{int(x):04d}/log.json")) for x in (a0,b0)]
def by(X,ok=lambda r:True):
    d=defaultdict(list)
    for r in X:
        if ok(r): d[r['subject']].append(r['score'])
    return {k:sum(v)/len(v) for k,v in d.items()}
random.seed(0)
for n,ok in (("all",lambda r:True),("no crashes",lambda r:not any(r['errs']) and not r['cut'])):
    a,b=by(A,ok),by(B,ok); D=[b[k]-a[k] for k in a if k in b]
    s=sorted(sum(random.choices(D,k=len(D)))/len(D) for _ in range(10000))
    print(f"{a0}->{b0}",n,len(D),"gain",round(sum(D)/len(D),4),"95%",round(s[250],4),round(s[9750],4),"better",sum(x>0 for x in D))
print("crashed paintings",[sum(any(r['errs']) for r in X) for X in (A,B)],"of",len(A),"code chars",[sum(len(c or '') for r in X for c in r['codes']) for X in (A,B)])
