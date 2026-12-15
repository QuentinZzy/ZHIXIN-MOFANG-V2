"""R05: fixed EOD reference patterns and five-data-day follow-up; private output only."""
import sys,runpy,csv,io,re,datetime as dt
from pathlib import Path
from decimal import Decimal as D
from collections import defaultdict,Counter
from statistics import median
import pandas as pd
r04,r01,archive,strict,frozen,out,*files=sys.argv[1:];out=Path(out).resolve();assert not any((p/'.git').exists() for p in [out,*out.parents]);out.mkdir(parents=True,exist_ok=True)
sys.argv=['r04',r01,archive,strict,str(out/'rebuild_r04'),*files];z=runpy.run_path(r04);by,wide,days,ix,meta,val,rows,x,v=(z[k] for k in ['by','wide','days','ix','meta','val','rows','x','v']);eps=D('.5')
keys=['end','code'];old=pd.read_csv(frozen,dtype={'code':str}).set_index(keys).sort_index();new=pd.read_csv(out/'rebuild_r04/references_PRIVATE.csv',dtype={'code':str}).set_index(keys).sort_index();pd.testing.assert_frame_equal(old,new,check_exact=False,atol=1e-10,rtol=1e-10)
durs=defaultdict(list)
for day,txt in z['texts']:
    if day not in ix:continue
    for r in csv.DictReader(io.StringIO(txt)):
        try:
            c=r['债券代码'];y=D(r['成交价']);u=D(r['估值修正久期（中债）']);mat=dt.datetime.strptime(r['到期日'][:10].replace('/','-'),'%Y-%m-%d').date().isoformat()
            if not c or not re.fullmatch(r'\d+(?:\.\d+)?[YD]',r['剩余期限']) or not y.is_finite() or not u.is_finite() or min(y,u)<=0 or mat<=day:continue
        except (ValueError,ArithmeticError,TypeError):continue
        durs[day,c].append(u)
durs={k:median(vv) for k,vv in durs.items()};pdur=x.groupby(['day','code']).dur.median().to_dict();assert set(durs)==set(pdur) and all(abs(float(u)-pdur[k])<1e-8 for k,u in durs.items())
def cls(v):return '?' if v is None else 'H' if v>=5 else 'L' if v<=-5 else 'N'
def direction(v):return 'unknown' if v is None else 'up' if v>eps else 'down' if v< -eps else 'flat'
def near(v,w):return (v is None and w is None) or (v is not None and w is not None and abs(float(v)-float(w))<1e-8)
result=[]
for r in rows:
    s,t,c=[r[k] for k in ['start','end','code']];u=durs[t,c];y=by[t][c];mat=meta[t,c][-1];h=r['hist_conservative_gap'];vg=r['valuation_gap'];pr=r['peer_residual'];pr=D(str(pr)) if pr is not None else None;pattern=''.join(cls(k) for k in [h,vg,pr])
    for version,cut in ([('old','2026-12-04'),('extension','2026-12-11')] if r['cohort']=='old' else [('increment','2026-12-11')]):
        ds=[d for d in days[ix[t]+1:ix[t]+6] if d<=cut];eligible=[d for d in ds if mat=='UNKNOWN' or d<mat];obs=[(d,(by[d][c]-y)*100) for d in eligible if c in by[d]];first=obs[0] if obs else ('',None);last=obs[-1] if obs else ('',None);dy=[b for d,b in obs];hp=[h+b for b in dy] if h is not None else [];vp=[(d,(val[d,c][0]-val[d,c][1])*100) for d,b in obs if (d,c) in val];vp_last=vp[-1][1] if vp and vp[-1][0]==last[0] else None;vg_delta=vp_last-vg if vp_last is not None and vg is not None else None;paired=(val[last[0],c][0]-val[t,c][0])*100 if obs and (last[0],c) in val and (t,c) in val else None
        p=wide.loc[eligible,c].dropna();delta=((p-float(y))*100).round(10);assert list(delta.index)==[d for d,b in obs] and all(near(b,delta[d]) for d,b in obs)
        q=dict(version=version,cohort=r['cohort'],start=s,end=t,code=c,pattern=pattern,history=h,valuation=vg,peer=pr,dur=u,available=len(ds),eligible=len(eligible),n=len(obs),first_date=first[0],last_date=last[0],first_dy=first[1],last_dy=last[1],first_state=direction(first[1]),last_state=direction(last[1]),max_loss=max([D(0)]+[u*b for b in dy]) if dy else None,any_worse=any(b>eps for b in dy) if dy else None,endpoint=bool(obs and len(ds)==5 and last[0]==ds[-1]),hist_last=hp[-1] if hp else None,hist_ever_below5=any(b<5 for b in hp) if hp else None,hist_last_below5=hp[-1]<5 if hp else None,hist_last_recover=hp[-1]<=0 if hp else None,val_last=vp_last,val_change=vg_delta,paired_follow_dy=paired,valuation_only_improve=vg_delta< -eps and paired>=-eps if vg_delta is not None and paired is not None else None)
        assert (q['first_state'],q['last_state'],q['any_worse'])==(direction(D(str(delta.iloc[0]))) if len(delta) else 'unknown',direction(D(str(delta.iloc[-1]))) if len(delta) else 'unknown',bool(delta.gt(.5).any()) if len(delta) else None);assert near(q['max_loss'],max(0,float(u)*delta.max()) if len(delta) else None)
        if h is not None and len(delta):
            hh=(delta+float(h)).round(10);assert near(q['hist_last'],hh.iloc[-1]) and (q['hist_ever_below5'],q['hist_last_below5'],q['hist_last_recover'])==(bool(hh.lt(5).any()),bool(hh.iloc[-1]<5),bool(hh.iloc[-1]<=0))
        if vp_last is not None:
            vv=(v.loc[last[0],c].py-v.loc[last[0],c].v)*100;assert near(vp_last,vv)
            if vg is not None:assert near(vg_delta,vv-(v.loc[t,c].py-v.loc[t,c].v)*100) and near(paired,(v.loc[last[0],c].py-v.loc[t,c].py)*100)
        result.append(q)
assert len(result)==11068 and len({(r['version'],r['end'],r['code']) for r in result})==len(result)
with (out/'follow_PRIVATE.csv').open('w',encoding='utf8',newline='') as fp:
    w=csv.DictWriter(fp,fieldnames=list(result[0]));w.writeheader();w.writerows(result)
print('PASS 5965 frozen references, 11068 follow-up windows with independent price/valuation checks')
for version in ['old','extension','increment']:
    q=[r for r in result if r['version']==version];groups={'all':q,'HHH':[r for r in q if r['pattern']=='HHH'],'HH_any':[r for r in q if r['pattern'][:2]=='HH'],'H_history':[r for r in q if r['pattern'][0]=='H'],'V_high':[r for r in q if r['pattern'][1]=='H'],'P_high':[r for r in q if r['pattern'][2]=='H'],'opposite_HV':[r for r in q if r['pattern'][:2] in ('HL','LH')],'NNN':[r for r in q if r['pattern']=='NNN'],'V_high_history_unknown':[r for r in q if r['pattern'][:2]=='?H']}
    for name,g in groups.items():
        print(version,name,len(g),'full',sum(r['available']==5 and r['eligible']==5 for r in g),'last',dict(Counter(r['last_state'] for r in g)),'worse',sum(r['any_worse'] is True for r in g),'endpoint',sum(r['endpoint'] for r in g),'historical below5',sum(r['hist_last_below5'] is True for r in g),'valuation-only',sum(r['valuation_only_improve'] is True for r in g))
