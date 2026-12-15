"""Independent pandas reconstruction of all candidate pairs and observed losses."""
import runpy,sys
from pathlib import Path
import pandas as pd
archive,out,r01out,*files=sys.argv[1:];out=Path(out)
sys.argv=['check',archive,r01out,*files]
z=runpy.run_path(str(Path(__file__).resolve().parent.parent/'r01'/'check_lab03_r01.py'))
a,x,wide,windows=(z[k] for k in ('a','x','wide','WINDOWS'))
a=a.merge(x.groupby(['day','code']).dur.median().rename('dur').reset_index(),on=['day','code'],validate='one_to_one')
jz=['江苏','浙江','江苏省','浙江省'];keys=['window','start','end','kind','a','b'];expected=[]
for w,s,stress,last in windows:
    t=stress or last;b=a[a.day.eq(s)&a.rating.isin(['AAA','AA+'])].copy();b=b[~b[['province','market','kind','urban']].eq('UNKNOWN').any(axis=1)];b['L']=((wide.loc[t,b.code].to_numpy()-b.y)*100).round(10)*b.dur;b['jz']=b.province.isin(jz);b['low']=b.active.isin(['0','1'])
    q=b.merge(b,on=['market','kind','urban'],suffixes=('_a','_b'));dd=(q.dur_b-q.dur_a).round(10);samep=q.province_a.eq(q.province_b);samer=q.rating_a.eq(q.rating_b)
    masks={'duration':samep&samer&dd.ge(1),'credit':samep&q.rating_a.eq('AAA')&q.rating_b.eq('AA+')&dd.abs().le(.25),'region':~samep&samer&~q.jz_a&q.jz_b&dd.abs().le(.25),'visibility':samep&samer&q.active_a.eq('>=4')&q.low_b&dd.abs().le(.25)}
    for kind,mask in masks.items():
        v=q[mask].copy();expected.append(pd.DataFrame(dict(window=w,start=s,end=t,kind=kind,a=v.code_a,b=v.code_b,a_y=v.y_a,b_y=v.y_b,a_dur=v.dur_a,b_dur=v.dur_b,same_active=v.active_a.eq(v.active_b),yield_gap=(v.y_b-v.y_a)*100,a_loss=v.L_a,b_loss=v.L_b,loss_gap=v.L_b-v.L_a)))
e=pd.concat(expected,ignore_index=True).set_index(keys).sort_index();p=pd.read_csv(out/'pairs_PRIVATE.csv',dtype={'a':str,'b':str}).set_index(keys).sort_index();assert e.index.is_unique and p.index.is_unique and e.index.equals(p.index),(len(e),len(p));assert e.same_active.equals(p.same_active)
for k in ['a_y','b_y','a_dur','b_dur','yield_gap','a_loss','b_loss','loss_gap']:
    assert e[k].isna().equals(p[k].isna()) and (e[k]-p[k]).abs().dropna().le(1e-8).all(),k
print('PASS independent pairs',len(p),'8 numeric fields, active equality, missingness and keys')
