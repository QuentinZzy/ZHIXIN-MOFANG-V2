"""R02 reproduction; all outputs PRIVATE, outside checkout. Python pandas/numpy."""
import argparse, hashlib, io, re, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

WINDOWS=[('W1','2026-10-27','2026-11-02','2026-11-03','2026-11-06'),('W2','2026-11-06','2026-11-16','2026-11-17','2026-11-20'),('W3','2026-11-20','2026-11-27','2026-11-30','2026-12-04')]

def load(archive):
    frames=[]; hashes=[]
    with zipfile.ZipFile(archive) as z:
        mn=next(n for n in z.namelist() if n.endswith('/05_archive/MANIFEST_SHA256.csv'))
        manifest=pd.read_csv(io.BytesIO(z.read(mn)),dtype=str).set_index('relative_path')
        for n in sorted(z.namelist()):
            m=re.search(r'/02_data/raw_snapshot/[^/]*?(\d{4}-\d{2}-\d{2})\.csv$',n)
            if not m: continue
            day=m.group(1); b=z.read(n); h=hashlib.sha256(b).hexdigest()
            rel=n.split('/02_data/',1)[1]
            assert h==manifest.loc['02_data/'+rel,'sha256']
            f=pd.read_csv(io.BytesIO(b),encoding='utf-8-sig',dtype=str)
            f.columns=f.columns.str.strip(); f['day']=day; frames.append(f); hashes.append((day,h,len(f)))
    raw=pd.concat(frames,ignore_index=True)
    assert len(hashes)==len(set(d for d,_,_ in hashes))==63 and len(raw)==56134
    return raw,pd.DataFrame(hashes,columns=['day','sha256','rows'])

def prepare(raw,dedup=False):
    x=raw.copy()
    if dedup: x=x.drop_duplicates(list(raw.columns[:22])+['day'])
    x=x.rename(columns={'债券代码':'code','方向':'direction','成交价':'y','估值修正久期（中债）':'dur','剩余期限':'term','到期日':'maturity','主体评级':'rating','所属交易市场':'market','省份':'province','债券类型':'kind','是否城投':'lgfv','经纪商':'broker'})
    x['y']=pd.to_numeric(x.y,errors='coerce'); x['dur']=pd.to_numeric(x.dur,errors='coerce')
    x['maturity']=pd.to_datetime(x.maturity,errors='coerce'); x['date']=pd.to_datetime(x.day)
    x['term_year']=pd.to_numeric(x.term.str[:-1],errors='coerce')*np.where(x.term.str.endswith('D',na=False),1/365.25,1)
    x=x[x.term.str.fullmatch(r'\d+(?:\.\d+)?[YD]',na=False)&x.y.gt(0)&x.dur.gt(0)&x.maturity.gt(x.date)&x.code.notna()].copy()
    x['tenor']=pd.cut(x.term_year,[-np.inf,1,3,5,np.inf],labels=['<=1','1-3','3-5','>5']).astype(str)
    def stable(s):
        u=s.dropna().unique(); return u[0] if len(u)==1 else 'UNKNOWN'
    agg=x.groupby(['day','code'],sort=True).agg(y=('y','median'),dur=('dur','median'),rating=('rating',stable),market=('market',stable),province=('province',stable),kind=('kind',stable),tenor=('tenor',stable),n=('y','size')).reset_index()
    dirs=x.groupby(['day','code','direction']).y.agg(['size','median']).unstack('direction')
    dirs.columns=[f'{a}_{b}' for a,b in dirs.columns]
    return x,agg.merge(dirs.reset_index(),on=['day','code'],how='left')

def study(agg,rawdays,eps=.5):
    days=[d for d in rawdays if '2026-10-08'<=d<='2026-12-04' and pd.Timestamp(d).weekday()<5]
    dmap={d:g.set_index('code') for d,g in agg.groupby('day')}
    def pair(s,t):
        a=dmap[s]; b=dmap[t]
        z=a.join(b[['y','size_GVN','size_TKN','median_GVN','median_TKN']],how='inner',rsuffix='_end')
        z['dy']=((z.y_end-z.y)*100).round(10); z['price_proxy']=-z.dur*z.dy
        z['start']=s; z['end']=t; return z
    def summary(z,n):
        d=z.dy
        return dict(pool=n,matched=len(z),unknown=n-len(z),coverage=len(z)/n if n else np.nan,median_bp=d.median(),up=int((d>eps).sum()),flat=int((d.abs()<=eps).sum()),down=int((d< -eps).sum()),q25=d.quantile(.25),q75=d.quantile(.75))
    daily=[]; pairs=[]
    for s,t in zip(days[:-1],days[1:]):
        z=pair(s,t); daily.append(dict(start=s,end=t,**summary(z,len(dmap[s])))); pairs.append(z.reset_index())
    win=[]; groups=[]; paths=[]; peers=[]; beh=[]; trio=[]; follow=[]; cases=[]
    for w,ref,s,r,tlast in WINDOWS:
        for name,a,b in [('pressure',ref,s),('first_recovery',s,r),('end_recovery',s,tlast)]:
            z=pair(a,b); win.append(dict(window=w,stage=name,start=a,end=b,**summary(z,len(dmap[a]))))
            if name in ['first_recovery','end_recovery']:
                for _,g in z.groupby(['rating','market','tenor']):
                    if len(g)<6 or any(str(v) in ['UNKNOWN','nan'] for v in g.iloc[0][['rating','market','tenor']]): continue
                    for c,row in g.iterrows():
                        med=g.drop(index=c).dy.median()
                        peers.append(dict(window=w,stage=name,code=c,peer_n=len(g)-1,peer_median=med,dy=row.dy,extra=row.dy-med,reverse=bool(med< -eps and row.dy>eps)))
                gvn=z[z.size_GVN.gt(0)&z.size_GVN_end.gt(0)]
                gd=((gvn.median_GVN_end-gvn.median_GVN)*100).round(10)
                beh.append(dict(window=w,stage=name,gvn_both=len(gvn),gvn_y_up=int((gd>eps).sum()),gvn_y_flat=int((gd.abs()<=eps).sum()),gvn_y_down=int((gd< -eps).sum())))
            if name=='end_recovery':
                for dim in ['rating','tenor','market']:
                    for k,g in dmap[a].groupby(dim):
                        groups.append(dict(window=w,dimension=dim,group=k,**summary(z[z[dim]==k],len(g))))
        anchor=dmap[s]; seen=set()
        for t in [d for d in days if r<=d<=tlast]:
            z=pair(s,t); seen.update(z.index); paths.append(dict(window=w,date=t,ever_seen=len(seen),**summary(z,len(anchor))))
        z1=pair(ref,s); z2=pair(s,tlast); tri=z1[['dy']].join(z2[['dy']],how='inner',rsuffix='_rec')
        hit=tri[tri.dy>eps]
        trio.append(dict(window=w,three_points=len(tri),pressure_up=len(hit),later_down=int((hit.dy_rec< -eps).sum()),later_up=int((hit.dy_rec>eps).sum()),later_flat=int((hit.dy_rec.abs()<=eps).sum())))
        rev=pair(s,r); rev=rev[rev.dy>eps]
        later=agg[(agg.day>r)&(agg.day<=tlast)&agg.code.isin(rev.index)][['day','code','y']].merge(rev[['y','y_end']],left_on='code',right_index=True,suffixes=('_later','_anchor'))
        later['vs_anchor']=((later.y_later-later.y_anchor)*100).round(10)
        later['vs_first']=((later.y_later-later.y_end)*100).round(10)
        f=later.sort_values('day').drop_duplicates('code')
        end=later[later.day==tlast]
        follow.append(dict(window=w,reverse=len(rev),first_min=rev.dy.min(),first_max=rev.dy.max(),any_followup=len(f),first_below=int((f.vs_anchor< -eps).sum()),first_flat=int((f.vs_anchor.abs()<=eps).sum()),first_above=int((f.vs_anchor>eps).sum()),improved_vs_first=int((f.vs_first< -eps).sum()),end_seen=len(end),end_below=int((end.vs_anchor< -eps).sum())))
        for c,row in rev.iterrows():
            q=later[later.code==c]
            cases.append(dict(window=w,code=c,start=s,first=r,rating=row.rating,market=row.market,first_y_bp=row.dy,followup_count=len(q),followup='; '.join(f'{v.day}: {v.vs_anchor:+.2f}BP' for v in q.itertuples())))
    return dict(daily=pd.DataFrame(daily),window=pd.DataFrame(win),groups=pd.DataFrame(groups),path=pd.DataFrame(paths),peers=pd.DataFrame(peers),gvn=pd.DataFrame(beh),triplets=pd.DataFrame(trio),pairs=pd.concat(pairs,ignore_index=True),followup=pd.DataFrame(follow),cases_PRIVATE=pd.DataFrame(cases))

def main():
    p=argparse.ArgumentParser();p.add_argument('archive');p.add_argument('output');args=p.parse_args()
    out=Path(args.output).resolve()
    checkout=Path(__file__).resolve().parents[3]
    if out==checkout or checkout in out.parents: p.error('Private output must be outside checkout')
    out.mkdir(parents=True,exist_ok=True)
    raw,manifest=load(args.archive); x,agg=prepare(raw)
    assert (len(x),len(agg),agg.code.nunique())==(42017,30964,12385)
    days=sorted(manifest.day); result=study(agg,days)
    for k,v in result.items(): v.to_csv(out/(k+'.csv'),index=False)
    manifest.to_csv(out/'input_hashes.csv',index=False)
    for eps in [0,1]: study(agg,days,eps)['window'].to_csv(out/f'window_eps{eps}.csv',index=False)
    _,a2=prepare(raw,True); study(a2,days)['window'].to_csv(out/'window_dedup.csv',index=False)
    for k in ['window','path','gvn','triplets','followup']: print(k,'\n',result[k].round(3).to_string(index=False))
    print('daily pairs:',len(result['pairs']),result['pairs'].code.nunique())
    print('peer summary:',result['peers'].groupby(['window','stage']).agg(n=('code','size'),reverse=('reverse','sum')).to_string())
if __name__=='__main__': main()
