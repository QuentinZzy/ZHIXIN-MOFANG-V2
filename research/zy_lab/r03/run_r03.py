"""R03 reproduction; all row-level outputs are PRIVATE, outside checkout."""
import argparse, sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'r02'))
from run_r02 import load,prepare,WINDOWS
EPS=.5
DIMS=['rating','tenor','province','kind','active']
def state(v,eps=EPS): return np.where(v>eps,1,np.where(v< -eps,-1,0))
def evaluate(raw,manifest,eps=EPS,include_special=False):
    x,a=prepare(raw); days=sorted(manifest.day)
    if not include_special: days=[d for d in days if pd.Timestamp(d).weekday()<5]
    dmap={d:g.set_index('code') for d,g in a.groupby('day')}
    for i,d in enumerate(days):
        if d not in dmap: continue
        history=pd.concat([dmap[h][['y']] for h in days[max(0,i-20):i] if h in dmap]) if i else pd.DataFrame(columns=['y'])
        n=history.groupby(level=0).size() if i else pd.Series(dtype=int)
        dmap[d]['active']=pd.cut(n.reindex(dmap[d].index).fillna(0),[-1,0,1,3,np.inf],labels=['0','1','2-3','>=4']).astype(str)
    core=[d for d in days if d>='2026-10-08']
    def pair(s,t):
        z=dmap[s].join(dmap[t][['y']],rsuffix='_end',how='inner')
        z['dy']=((z.y_end-z.y)*100).round(10);z['sign']=state(z.dy,eps);return z
    def summary(z,n):
        return dict(pool=n,matched=len(z),up=int((z.sign==1).sum()),flat=int((z.sign==0).sum()),down=int((z.sign==-1).sum()),median=z.dy.median())
    def direction(z,min_n):
        if len(z)<min_n:return 0
        return 1 if (z.sign==1).mean()>=2/3 else -1 if (z.sign==-1).mean()>=2/3 else 0
    dayrows=[];group=[];first=[];fgroups=[];cases=[];allpairs=[]
    for s,t in zip(core[:-1],core[1:]):
        z=pair(s,t);a0=dmap[s];di=direction(z,20)
        row=dict(start=s,end=t,**summary(z,len(a0)),direction=di)
        allpairs.append(z.assign(start=s,end=t).reset_index())
        for dim in DIMS:
            gd=[]
            for k,p in a0.groupby(dim,dropna=False):
                v=z[z[dim]==k];out=z[z[dim]!=k];gdir=direction(v,5);rest=direction(out,20)
                good=str(k) not in ['UNKNOWN','nan',''] and pd.notna(k)
                gd.append((len(v),gdir,good,rest))
                group.append(dict(start=s,end=t,dim=dim,group=k,**summary(v,len(p)),market_direction=di,rest_direction=rest,group_direction=gdir,known=good))
            row[dim+'_eligible']=sum(m>=5 and good for m,g,good,r in gd)
            row[dim+'_agree']=sum(m>=5 and good and di!=0 and g==di for m,g,good,r in gd)
            row[dim+'_oppose']=sum(m>=5 and good and di!=0 and g==-di for m,g,good,r in gd)
            row[dim+'_rest_agree']=sum(m>=5 and good and r!=0 and g==r for m,g,good,r in gd)
            row[dim+'_rest_oppose']=sum(m>=5 and good and r!=0 and g==-r for m,g,good,r in gd)
        dayrows.append(row)
    for w,ref,pressure,repair,last in WINDOWS:
        for phase,s,t0,t1,desired in [('pressure',ref,ref,pressure,1),('repair',pressure,pressure,last,-1)]:
            anchor=dmap[s];observed=set();ever=set();fseen={};fmove={}
            for t in [d for d in core if t0<d<=t1]:
                z=pair(s,t);ids=set(z.index);move=set(z.index[z.sign==desired]);new_seen=ids-observed;new_move=move-ever
                repeat=ids&observed;revisited=move&ever;contrary=set(z.index[z.sign==-desired]);flip=contrary&ever
                first.append(dict(window=w,phase=phase,anchor=s,date=t,pool=len(anchor),seen=len(ids),first_seen=len(new_seen),ever_seen=len(observed|ids),moving=len(move),first_move=len(new_move),new_seen_move=len(move&new_seen),repeat_seen_first_move=len(new_move&repeat),repeated_move=len(revisited),opposite=len(contrary),opposite_after_move=len(flip),ever_move=len(ever|move)))
                for c in new_seen:fseen[c]=t
                for c in new_move:fmove[c]=t
                for c in flip:cases.append(dict(window=w,phase=phase,code=c,first_move=fmove[c],opposite_date=t,opposite_bp=z.loc[c,'dy']))
                observed|=ids;ever|=move
            for dim in DIMS:
                for k,g in anchor.groupby(dim,dropna=False):
                    codes=set(g.index);se=codes&observed;mo=codes&ever;firstdates=[fmove[c] for c in mo]
                    fgroups.append(dict(window=w,phase=phase,dim=dim,group=k,pool=len(codes),ever_seen=len(se),ever_move=len(mo),first_date=min(firstdates) if firstdates else '',first_move_on_first_day=sum(fmove[c]==next(d for d in core if d>s) for c in mo),first_move_when_first_seen=sum(fmove[c]==fseen[c] for c in mo)))
    return {k:pd.DataFrame(v) for k,v in [('daily',dayrows),('groups',group),('first',first),('first_groups',fgroups),('reversal_cases_PRIVATE',cases)]},pd.concat(allpairs,ignore_index=True),x
def main():
    p=argparse.ArgumentParser();p.add_argument('archive');p.add_argument('out');args=p.parse_args();out=Path(args.out).resolve();checkout=Path(__file__).resolve().parents[3]
    if out==checkout or checkout in out.parents:p.error('private output outside repository required')
    out.mkdir(parents=True,exist_ok=True);raw,manifest=load(args.archive);r,pairs,x=evaluate(raw,manifest)
    assert (len(x),len(x.groupby(['day','code'])),x.code.nunique())==(42017,30964,12385)
    for k,v in r.items():v.to_csv(out/(k+'.csv'),index=False)
    pairs.to_csv(out/'pairs_PRIVATE.csv',index=False)
    for name,ep in [('eps0',0),('eps1',1)]:
        # Reclassify already matched observations; same sample and endpoint differences.
        rows=[]
        for (s,t),g in pairs.groupby(['start','end']):
            sign=state(g.dy,ep);n=len(g);u=int((sign==1).sum());d=int((sign==-1).sum())
            rows.append(dict(start=s,end=t,matched=n,up=u,flat=n-u-d,down=d,direction=1 if n>=20 and 3*u>=2*n else -1 if n>=20 and 3*d>=2*n else 0))
        pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False)
    print(r['daily'].direction.value_counts());print(r['first'].to_string(index=False))
if __name__=='__main__':main()
