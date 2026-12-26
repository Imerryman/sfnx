#!/usr/bin/env python3
"""Are the words that the service wrote words that the model would write? The limits stand below and are fixed before a run.

    talk_judge.py RUN_FOLDER META.json [API_FOLDER]      the verdict on a run's .lgr files
    talk_judge.py --prove BANK.lgr...                    the rule against drawn words: clean ones must pass, planted faults must fail

Every scored place has the engine's own distribution (its 64 likeliest tokens and the sum over all) and the token that was really written there.
If a token was drawn from that very distribution, its cost is on average the distribution's entropy: what is over is the distance between who
wrote and who scores. Nothing has to be repeated under load for that: the words were written under load."""
import json,math,random,struct,sys
from pathlib import Path

RARE=1e-5
LIMITS=dict(own_all=.02,own_each=.06,own_hits=-.015,ref_each=.15,ref_deeper=.06,ref_hits=-.03,api_kl=.10,api_first=.93,moved_kl=.02,moved_first=.97)

def load(path):
    b=Path(path).read_bytes(); assert b[:4]==b'LGR1',path; k,n=struct.unpack_from('<Ii',b,4); at=12+4*n; ns,=struct.unpack_from('<i',b,at); at+=4; rec=struct.Struct('<if'+'if'*k); out=[]
    for _ in range(ns):
        r=rec.unpack_from(b,at); at+=rec.size; out.append((r[0],r[1],r[2::2],r[3::2]))
    return n,out

def dist(step,whole):
    """[(token, probability)], likeliest first. whole: over the full vocabulary, the tokens past the 64 as one bin (token -1). Else among the 64 alone, as the service draws."""
    tok,lse,ids,v=step
    if whole:
        p=[math.exp(x-lse) for x in v]; rest=max(1-sum(p),1e-12); return list(zip(ids,p))+[(-1,rest)]
    m=max(v); e=[math.exp(x-m) for x in v]; s=sum(e); return [(i,x/s) for i,x in zip(ids,e)]

def tally(pairs):
    """pairs of (distribution, token) -> the sums the rule needs"""
    n=over=var=hit=want=rare=rare_want=ent=out=0
    for d,t in pairs:
        p=dict(d); q=p.get(t)
        if q is None:
            if -1 in p: q=p[-1]
            else: q=min(p.values())*.5; out+=1
        lg=[(x,math.log(x)) for x in p.values() if x>0]; h=-sum(x*l for x,l in lg); n+=1; ent+=h
        over+=-math.log(q)-h; var+=max(0,sum(x*l*l for x,l in lg)-h*h); hit+=t==d[0][0]; want+=d[0][1]
        rare+=q<RARE or t not in p and -1 not in p; rare_want+=sum(x for x in p.values() if x<RARE)
    return dict(n=n,over=over/n,err=math.sqrt(var)/n,entropy=ent/n,hit=hit/n,want=want/n,rare=rare,rare_want=rare_want,outside=out)

def rare_limit(t): return math.ceil(t['rare_want']+3*math.sqrt(t['rare_want'])+3)

def kl(a,b):
    am,bm=dict(zip(a[2],a[3])),dict(zip(b[2],b[3])); return sum(math.exp(p)*(p-q) for t in set(am)|set(bm) for p,q in ((am.get(t,a[3][-1])-a[1],bm.get(t,b[3][-1])-b[1]),))

def line(name,t,more=''): return f"{name:15s} {t['n']:6d} words  over the entropy {t['over']:+.4f} (±{t['err']:.4f})  first choice {100*t['hit']:.1f}% (expected {100*t['want']:.1f}%)  under 1e-5: {t['rare']} (expected {t['rare_want']:.1f}){more}"

def join(ts):
    n=sum(t['n'] for t in ts); f=lambda k:sum(t[k]*t['n'] for t in ts)/n
    return dict(n=n,over=f('over'),err=math.sqrt(sum((t['err']*t['n'])**2 for t in ts))/n,entropy=f('entropy'),hit=f('hit'),want=f('want'),rare=sum(t['rare'] for t in ts),rare_want=sum(t['rare_want'] for t in ts),outside=sum(t['outside'] for t in ts))

def own_rule(ts):
    a=join(list(ts.values())); bad=[]
    if a['over']>LIMITS['own_all']: bad.append(f"all together {a['over']:+.4f} over the entropy, limit {LIMITS['own_all']}")
    for k,t in ts.items():
        if t['over']>LIMITS['own_each']: bad.append(f"{k}: {t['over']:+.4f} over the entropy, limit {LIMITS['own_each']}")
    if a['hit']-a['want']<LIMITS['own_hits']: bad.append(f"first choices {100*(a['hit']-a['want']):+.2f} points from expected, limit {100*LIMITS['own_hits']}")
    if a['rare']>rare_limit(a): bad.append(f"{a['rare']} words that the engine alone holds for all but impossible, limit {rare_limit(a)}")
    return a,bad

def judge(run,meta,api=None):
    run=Path(run); M=json.load(open(meta)); own={}; ref={}; bad=[]; gone=[]; steps={}
    for m in M:
        f=run/f"{m['name']}.lgr"
        if not f.exists(): gone.append(m['name']); continue
        n,s=load(f); assert n==m['prompt'] and len(s)==m['scored'],(m['name'],n,len(s)); steps[m['name']]=s
        if m['kind']=='own': own[m['name']]=tally((dist(x,False),x[0]) for x in s)
        elif m['kind']=='ref': ref[m['name']]=tally((dist(x,True),x[0]) for x in s)
    print('1. Written by the service under load, scored by the engine alone with nothing moving')
    for m in M:
        if m['name'] in own: print('  ',line(m['name'],own[m['name']],f"  | {m['others']} others writing, {m['moved']} experts moved, {m['status']}"))
    if own: a,b=own_rule(own); print('  ',line('all',a)); bad+=[('own',x) for x in b]
    print('2. Written by the original weights on a foreign engine (vLLM, AMD), scored by ours with the Q2 file')
    for m in M:
        if m['name'] in ref:
            t=ref[m['name']]; print('  ',line(m['name'],t,f"  | {m['prompt']} words before"))
            if t['over']>LIMITS['ref_each']: bad.append(('ref',f"{m['name']}: {t['over']:+.4f}, limit {LIMITS['ref_each']}"))
            if t['hit']-t['want']<LIMITS['ref_hits']: bad.append(('ref',f"{m['name']}: first choices {100*(t['hit']-t['want']):+.1f} points from expected"))
    order=[m['name'] for m in sorted(M,key=lambda m:m['prompt']) if m['name'] in ref]
    if len(order)>=4:
        near,deep=join([ref[k] for k in order[:2]]),join([ref[k] for k in order[-2:]]); d=deep['over']-near['over']; e=math.hypot(deep['err'],near['err']); print(f"   deep against near: {d:+.4f} (±{e:.4f}), limit {LIMITS['ref_deeper']}")
        if d>LIMITS['ref_deeper']: bad.append(('ref',f"the distance grows with the depth by {d:+.4f}, limit {LIMITS['ref_deeper']}"))
    if api:
        print("3. DeepSeek's own published probabilities (its API, five likeliest a word)"); ks=[];same=n=0
        for m in M:
            if m['kind']!='api' or m['name'] not in steps: continue
            T=json.load(open(Path(api)/f"{m['name']}.ids5.json")); k1=[];s1=0
            for five,x in zip(T,steps[m['name']]):
                p=[(t,math.exp(l)) for t,l in five if t is not None]; s=sum(q for _,q in p); own_=dict(zip(x[2],x[3])); low=x[3][-1]
                q=[math.exp(own_.get(t,low)-x[1]) for t,_ in p]; r=sum(q); k1.append(sum(a/s*(math.log(a/s)-math.log(b/r)) for (_,a),b in zip(p,q))); s1+=five[0][0]==x[2][0]
            print(f"   {m['name']:15s} {len(k1)} words  KL {sum(k1)/len(k1):.4f}  same first choice {100*s1/len(k1):.1f}%"); ks+=k1; same+=s1; n+=len(k1)
        if n:
            print(f"   all             {n} words  KL {sum(ks)/n:.4f} (limit {LIMITS['api_kl']})  same first choice {100*same/n:.1f}% (limit {100*LIMITS['api_first']:.0f}%)")
            if sum(ks)/n>LIMITS['api_kl'] or same/n<LIMITS['api_first']: bad.append(('api',f"KL {sum(ks)/n:.4f}, first choice {100*same/n:.1f}%"))
    f=run/'moved.lgr'
    if f.exists():
        _,b=load(f); a=steps[json.load(open(meta))[0]['moved_of']]; k=[kl(x,y) for x,y in zip(a,b)]; s=sum(x[2][0]==y[2][0] for x,y in zip(a,b))/len(k); print(f"4. The same text alone and while experts move: KL {sum(k)/len(k):.5f} (limit {LIMITS['moved_kl']}), same first choice {100*s:.1f}% (limit {100*LIMITS['moved_first']:.0f}%)")
        if sum(k)/len(k)>LIMITS['moved_kl'] or s<LIMITS['moved_first']: bad.append(('moved',f"KL {sum(k)/len(k):.4f}, first choice {100*s:.1f}%"))
    else: gone.append('moved')
    if gone: print('NOT SCORED (time ran out, or it failed):',' '.join(gone))
    for w,x in bad: print('OVER THE LIMIT',w,'-',x)
    enough=len(own)>=4 and len(ref)>=4; print('VERDICT:','FAULT SIGNS' if bad else 'all limits kept' if enough else 'too little was scored for a verdict'); return 1 if bad else 0 if enough else 2

def prove(files):
    bank=[s for f in files for s in load(f)[1]]; random.seed(11); D=[dist(s,False) for s in bank]; draw=lambda d:random.choices([t for t,_ in d],[p for _,p in d])[0]; all_=[t for s in bank for t in s[2]]; sizes=(5000,4000,4000,3561,4000,4000)
    print(len(bank),'real distributions')
    def trial(fault):
        ts={}
        for i,n in enumerate(sizes):
            pr=[]
            for _ in range(n):
                d=random.choice(D); t=draw(d)
                if fault=='wrong word 1 in 1000' and random.random()<.001: t=random.choice(all_)
                if fault=='wrong word 1 in 3000' and random.random()<1/3000: t=random.choice(all_)
                if fault=='another place\'s numbers 1 in 200' and random.random()<.005: t=draw(random.choice(D))
                if fault=='temperature 1.1': t=random.choices([x for x,_ in d],[p**(1/1.1) for _,p in d])[0]
                if fault=='noise 0.5 on every logit': t=random.choices([x for x,_ in d],[p*math.exp(random.gauss(0,.5)) for _,p in d])[0]
                pr.append((d,t))
            ts[f'part{i}']=tally(pr)
        return own_rule(ts)
    for fault,n in (('none',12),('wrong word 1 in 1000',4),('wrong word 1 in 3000',4),("another place's numbers 1 in 200",4),('temperature 1.1',4),('noise 0.5 on every logit',4)):
        r=[trial(fault) for _ in range(n)]; print(f"{fault:34s} fails {sum(bool(b) for _,b in r)} of {n}; over the entropy {min(a['over'] for a,_ in r):+.4f} to {max(a['over'] for a,_ in r):+.4f}; under 1e-5: {min(a['rare'] for a,_ in r)} to {max(a['rare'] for a,_ in r)} (limit {rare_limit(r[0][0])})",flush=True)

if __name__=='__main__':
    if sys.argv[1]=='--prove': prove(sys.argv[2:])
    else: sys.exit(judge(*sys.argv[1:4]))
