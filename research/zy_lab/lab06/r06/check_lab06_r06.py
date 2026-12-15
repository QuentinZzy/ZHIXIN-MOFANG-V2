"""Final limited replay; aggregate only. Usage: python check_lab06_r06.py R05_SUPPLEMENT R04_SCRIPT ARCHIVE NEW_CSV1 ... NEW_CSV5"""
import sys,runpy
from decimal import Decimal as D
from statistics import median
from collections import Counter
import pandas as pd
prior,r04,*inputs=sys.argv[1:];sys.argv=['r05',r04,*inputs];z=runpy.run_path(prior);p=z['z'];wide=p['wide'];days=p['days'];ix=p['ix'];cut='2026-12-04'
def verify(co,window,price):
    seen=[];ad=[]
    for c,t,u,mat in co:
        ds=[d for d in days[ix[t]+1:ix[t]+window+1] if d<=cut and (mat=='UNKNOWN' or d<mat)]
        v=((wide.loc[ds,c].dropna()-wide.loc[t,c])*100).round(10);loss=v*float(u) if price else v
        if len(v):seen.append(v);h=loss.gt(.5);ad.append((bool(h.any()),bool(h.iloc[0])))
    return len(co),len(seen),sum(a for a,b in ad),sum(b for a,b in ad)
assert verify(p['G'],3,False)==(40,18,3,3)
assert verify(p['R'],5,True)==(148,57,17,14)
assert verify(p['P'],5,False)==(5,2,1,1)
assert verify(p['HH'],5,False)==(292,140,48,48)
rows=z['rows'];eligible=[r for r in rows if r['mature']];ad=[r for r in rows if r['adverse']];fresh=[r for r in rows if r['fresh']]
assert len(eligible)==284 and len(ad)==48 and len(fresh)==138
assert [sum(r['caps'][k][0]>=0 for r in eligible) for k in ['base','stress25','carry50','carry150']]==[204,68,160,237]
assert (sum(r['maxloss']>r['T'] for r in ad),sum(r['maxloss']>D(100)*30/365 for r in ad),sum(r['space']<=0 for r in fresh),sum(r['hold']<=0 for r in fresh))==(16,34,23,10)
assert median(r['maxloss'] for r in ad)==D('12.5616')
print('PASS final limited replay: four cohort counts and R05 scenario checks; no trading validation')
