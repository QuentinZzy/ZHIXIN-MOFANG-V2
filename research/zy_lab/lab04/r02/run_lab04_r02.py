"""R02: chronological response and first stabilization, private output only."""
import sys,runpy,csv
from pathlib import Path
from decimal import Decimal as D
from collections import defaultdict,Counter
from statistics import median
import pandas as pd
archive,out,*files=sys.argv[1:];out=Path(out).resolve();assert '/research/zy_lab' not in str(out)
root=Path(__file__).resolve().parent;prior=root.parent/'r01'/'run_lab04_r01.py'
if not prior.exists():prior=root.parent/'lab04_r01'/'run_lab04_r01.py'
sys.argv=['r01',archive,str(out/'rebuild_r01'),*files];z=runpy.run_path(str(prior));E,by,days,ix,wide,panel,f=(z[k] for k in ['E','by','days','ix','wide','panel','f'])
EPS=D('.5');CUT='2026-12-04'
def sign(v):return 'unknown' if v is None else 'up' if v>EPS else 'down' if v< -EPS else 'flat'
all_y=defaultdict(dict)
for c,obs in by.items():
    for d,v in obs.items():all_y[d][c]=v[0]
def study(cut,h,waves):
    steps=[];events=[]
    for w,c,event,y0,u,mat,ref,l,tk,early in E:
        if w not in waves:continue
        ds=[d for d in days if event<d<=cut][:h];obs=[event]+[d for d in ds if d in by[c] and d<mat];prev=None;rr=[]
        for p,t in zip(obs,obs[1:]):
            y=by[c][t][0];dy=(y-by[c][p][0])*100;v=dy*u;gap=ix[t]-ix[p];state=sign(v);rate=v/gap;speed='NA'
            if prev is not None and prev[0]=='up' and state=='up':speed='slower' if rate<prev[1]-EPS else 'faster' if rate>prev[1]+EPS else 'near'
            loss=(y-y0)*100*u;peer=[(all_y[t][k]-all_y[p][k])*100 for k in all_y[t].keys()&all_y[p].keys() if k!=c];med=median(peer) if len(peer)>=20 else None;market='unknown'
            if med is not None:market='up' if sum(x>EPS for x in peer)*3>=2*len(peer) else 'down' if sum(x< -EPS for x in peer)*3>=2*len(peer) else 'other'
            dirs='|'.join(sorted({x[3] for x in panel[t,c]}));rr.append(dict(wave=w,code=c,event=event,prev=p,day=t,gap=gap,dy=dy,step=v,loss=loss,state=state,rate=rate,speed=speed,peer_n=len(peer),peer_med=med,market=market,relative=sign(dy-med) if med is not None else 'unknown',dirs=dirs));prev=(state,rate)
        steps.extend(rr);s=next((r for r in rr if r['state']!='up'),None);below=next((r['day'] for r in rr if r['loss']<l-EPS),'');fd=[d for d in days if s['day']<d<=cut][:3] if s else [];follow=[(d,(by[c][d][0]-by[c][s['day']][0])*100*u) for d in fd if d in by[c] and d<mat]
        events.append(dict(wave=w,code=c,event=event,available=len(ds),n=len(rr),first=rr[0]['state'] if rr else 'unknown',stop=s['day'] if s else '',stop_state=s['state'] if s else 'unknown',stop_gap=s['gap'] if s else None,stop_loss=s['loss'] if s else None,stop_vs_event=sign(s['loss']-l) if s else 'unknown',stop_market=s['market'] if s else 'unknown',stop_relative=s['relative'] if s else 'unknown',stop_dirs=s['dirs'] if s else '',below=below,slow=any(r['speed']=='slower' for r in rr),follow_available=len(fd) if s else None,follow_date=follow[0][0] if follow else '',follow=sign(follow[0][1]) if follow else 'unknown',follow_bp=follow[0][1] if follow else None,any_reup=any(v>EPS for _,v in follow) if follow else None))
    return steps,events
# Independent pandas reconstruction from R01 independently aggregated raw panel.
def verify(cut,h,waves,steps,events):
    a=z['g'].direction.agg(lambda x:'|'.join(sorted(set(x))));sm={(r['wave'],r['code'],r['day']):r for r in steps};em={(r['wave'],r['code']):r for r in events};checked=0
    for w,c,e,y0,u,mat,ref,l,tk,early in E:
        if w not in waves:continue
        ds=[d for d in days if e<d<=cut][:h];series=wide.loc[[e]+[d for d in ds if d<mat],c].dropna();v=pd.DataFrame({'y':series});v['dy']=(v.y.diff()*100).round(10);v['step']=(v.dy*float(u)).round(10);v['loss']=((v.y-float(y0))*100*float(u)).round(10);v['gap']=[None]+[ix[t]-ix[p] for p,t in zip(v.index,v.index[1:])];v['rate']=v.step/v.gap;v['state']=v.step.map(lambda x:sign(D(str(x))) if pd.notna(x) else 'unknown');mask=v.state.eq('up')&v.state.shift().eq('up');v['speed']='NA';v.loc[mask,'speed']=v.rate.diff().round(10)[mask].map(lambda x:'slower' if x<-.5 else 'faster' if x>.5 else 'near');v=v.iloc[1:];stops=v[v.state.ne('up')];below=v[v.loss.lt(float(l)-.5-1e-10)];r=em[w,c];assert (r['n'],r['first'],r['stop'],r['below'],r['slow'])==(len(v),v.state.iloc[0] if len(v) else 'unknown',stops.index[0] if len(stops) else '',below.index[0] if len(below) else '',v.speed.eq('slower').any())
        for t,row in v.iterrows():
            s=sm[w,c,t];p=s['prev'];peers=((wide.loc[t]-wide.loc[p])*100).round(10).dropna().drop(c);n=len(peers);m=peers.median() if n>=20 else None;market='unknown' if m is None else 'up' if peers.gt(.5).sum()*3>=2*n else 'down' if peers.lt(-.5).sum()*3>=2*n else 'other';rel=sign(D(str(round(row.dy-m,10)))) if m is not None else 'unknown';assert (s['state'],s['speed'],s['gap'],s['peer_n'],s['market'],s['relative'],s['dirs'])==(row.state,row.speed,row.gap,n,market,rel,a.loc[t,c]);assert all(abs(float(s[k])-row[k])<1e-8 for k in ['dy','step','loss','rate']);assert s['peer_med'] is None if m is None else abs(float(s['peer_med'])-m)<1e-8;checked+=1
        if len(stops):
            t=stops.index[0];fd=[d for d in days if t<d<=cut][:3];q=((wide.loc[[d for d in fd if d<mat],c]-wide.loc[t,c])*100*float(u)).round(10).dropna();assert (r['stop_state'],r['stop_gap'],r['stop_vs_event'],r['follow_available'],r['follow_date'],r['follow'],r['any_reup'])==(stops.state.iloc[0],stops.gap.iloc[0],sign(D(str(round(stops.loss.iloc[0]-float(l),10)))),len(fd),q.index[0] if len(q) else '',sign(D(str(q.iloc[0]))) if len(q) else 'unknown',bool(q.gt(.5).any()) if len(q) else None);assert abs(float(r['stop_loss'])-stops.loss.iloc[0])<1e-8
            if len(q):assert abs(float(r['follow_bp'])-q.iloc[0])<1e-8
    assert checked==len(steps);print('PASS',cut,h,len(events),checked)
for name,cut,h,waves in [('old5',CUT,5,('W1','W2','W3')),('extended10',days[-1],10,('W3',))]:
    s,e=study(cut,h,waves);verify(cut,h,waves,s,e)
    for suffix,rows in [('steps',s),('events',e)]:
        out.mkdir(parents=True,exist_ok=True)
        with (out/f'{name}_{suffix}_PRIVATE.csv').open('w',encoding='utf8',newline='') as fp:
            wr=csv.DictWriter(fp,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
    for w in waves:
        v=[r for r in e if r['wave']==w];q=[r for r in v if r['stop']];print(name,w,'first',dict(Counter(r['first'] for r in v)),'stop',len(q),dict(Counter(r['stop_state'] for r in q)),'vs_event',dict(Counter(r['stop_vs_event'] for r in q)),'below',sum(bool(r['below']) for r in v),'slow',sum(r['slow'] for r in v),'market',dict(Counter(r['stop_market'] for r in q)),'follow',dict(Counter(r['follow'] for r in q)))
