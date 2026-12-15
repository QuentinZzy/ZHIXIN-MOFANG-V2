"""LAB06 R03: first observed threshold crossing, not occurrence time; aggregate only."""
import sys,runpy,hashlib
from pathlib import Path
from collections import Counter,defaultdict
from decimal import Decimal as D
from statistics import median
import pandas as pd
prior,archive,excel,expected_hash,*files=sys.argv[1:]
assert hashlib.sha256(Path(excel).read_bytes()).hexdigest()==expected_hash
sys.argv=['r01',archive,*files];z=runpy.run_path(prior)
by,days,ix,fixed,wide,W=(z[k] for k in ['by','days','ix','fixed','wide','W'])
m=pd.read_excel(excel,sheet_name='去重后数据',dtype=str);assert len(m)==36400 and m['证券代码'].is_unique
mp=dict(zip(m['证券代码'],m['公司名称'].str.strip()));assert all(mp.values())
rows=[];daily=[];pairs=[]
for w,rs,re_,start,peak,end in W:
    pool=fixed[w];cut='2026-12-11' if w=='W3' else end;ds=[d for d in days if start<=d<=cut];repair=next(d for d in ds if d>peak)
    p=pd.DataFrame.from_dict(pool,orient='index',columns=['y','dur','mat']);p[['y','dur']]=p[['y','dur']].astype(float)
    L=((wide.loc[ds,p.index]-p.y)*100*p.dur).round(10);L=L.where(pd.DataFrame([p.mat.gt(t).to_numpy() for t in ds],index=ds,columns=p.index))
    seen=defaultdict(list)
    for t in ds:
        phase='pressure' if t<=peak else 'repair' if t<=end else 'extension';s=days[ix[t]-1]
        obs={c:(by[t][c][0]-y)*100*u for c,(y,u,mat) in pool.items() if mat>t and c in by[t]};assert set(obs)==set(L.loc[t].dropna().index)
        same=defaultdict(list)
        for c in obs:
            if c in mp:same[mp[c]].append(c)
        past=L.loc[L.index<t];known=past.notna().any();prev=past.ffill().iloc[-1] if len(past) else pd.Series(float('nan'),index=p.index)
        for k in (10,20,50):
            hit={c for c,v in obs.items() if v>=k};new={c for c in hit if not any(v>=k for d,v in seen[c])};before={c for c in new if seen[c]};rebreak={c for c in hit-new if seen[c][-1][1]<k};improve={c for c,v in obs.items() if v<k and seen[c] and seen[c][-1][1]>=k}
            h=L.loc[t].ge(k-1e-9);ever=past.ge(k-1e-9).any();fresh=h&~ever
            assert new==set(fresh.index[fresh]) and before==set(fresh.index[fresh&known]) and rebreak==set(h.index[h&ever&prev.lt(k-1e-9)]) and improve==set(h.index[L.loc[t].notna()&~h&prev.ge(k-1e-9)])
            daily.append((w,phase,t,k,len(new),len(before),len(new-before),len(rebreak),len(improve)))
            for c in new:
                prevd,prevl=seen[c][-1] if seen[c] else ('',None);q=past[c].dropna();assert prevd==(q.index[-1] if len(q) else '') and (prevl is None if not len(q) else abs(float(prevl)-q.iloc[-1])<1e-8)
                gap=ix[t]-ix[prevd] if prevd else None;delta=obs[c]-prevl if prevd else None;where='first' if not prevd else 'before' if prevd<repair else 'repair' if prevd<=end else 'extension'
                peers=[i for i in same.get(mp.get(c),[]) if i!=c];peerhit=sum(obs[i]>=k for i in peers);assert peerhit==L.loc[t,peers].ge(k-1e-9).sum()
                rows.append(dict(w=w,phase=phase,t=t,k=k,c=c,prior=where,gap=gap,delta=delta,loss=obs[c],mapped=c in mp,peer_n=len(peers),peer_hit=peerhit))
        for c,v in obs.items():
            if c in by[s]:
                delta=(by[t][c][0]-by[s][c][0])*100*pool[c][1];assert abs(float(delta)-(wide.loc[t,c]-wide.loc[s,c])*100*float(pool[c][1]))<1e-8
                pairs.append((w,phase,t,delta))
            seen[c].append((t,v))
expected=[(131,30,101,0,21),(95,26,69,0,28),(8,3,5,0,10),(315,51,264,0,7),(271,54,217,0,14),(128,37,91,0,16),(475,68,407,0,54),(380,64,316,0,62),(150,25,125,1,40)]
for (w,k),e in zip([(w,k) for w,*_ in W for k in (10,20,50)],expected):
    q=[r for r in daily if r[0]==w and r[1]=='repair' and r[3]==k];assert tuple(sum(r[j] for r in q) for j in range(4,9))==e
for k,e in [(10,(921,772,147,2,1,1,1)),(20,(746,602,142,2,2,1,1)),(50,(286,221,65,0,0,0,0))]:
    q=[r for r in rows if r['phase']=='repair' and r['k']==k];inside=[r for r in q if r['prior']=='repair'];v=(len(q),sum(r['prior']=='first' for r in q),sum(r['prior']=='before' for r in q),len(inside),sum(r['gap']==1 for r in inside),sum(r['delta']>=10 for r in inside),sum(r['delta']>=20 for r in inside));assert v==e;print('old repair',k,v)
for phase in ['pressure','repair','extension']:
    for k in (10,20,50):
        q=[r for r in rows if r['phase']==phase and r['k']==k];print('cross',phase,k,len(q),Counter(r['prior'] for r in q),'adjacent',sum(r['gap']==1 for r in q),'adjacent_delta20',sum(r['gap']==1 and r['delta']>=20 for r in q),'mapped',sum(r['mapped'] for r in q),'same_name_seen',sum(r['peer_n']>0 for r in q),'same_name_all_hit',sum(r['peer_n']>0 and r['peer_n']==r['peer_hit'] for r in q))
for w,*_ in W:
    q=[r for r in rows if r['phase']=='repair' and r['w']==w and r['k']==20 and r['prior']=='before'];print('gap median',w,len(q),median(r['gap'] for r in q))
for phase in ['repair','extension']:
    q=[v for w,p,t,v in pairs if p==phase];print('paired',phase,len(q),sum(v<0 for v in q),sum(v>=10 for v in q),sum(v>=20 for v in q))
assert (sum(p=='repair' for w,p,t,v in pairs),sum(p=='repair' and v<0 for w,p,t,v in pairs),sum(p=='repair' and v>=20 for w,p,t,v in pairs))==(351,259,4)
print('extension 20 daily',*[r for r in daily if r[1]=='extension' and r[3]==20],sep='\n')
print('PASS original 9 sensitivity rows and 3 timing rows; all daily crossing identities and observed prior dates; separate W3 extension')
