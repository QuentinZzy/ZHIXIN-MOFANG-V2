import unittest,sys
from pathlib import Path
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1] / "src" / "v01"))
from run_e01 import prepare,cohort,compare
class TestE01(unittest.TestCase):
    def test_units_and_missing(self):
        rows=[]
        for i,d in enumerate([.5,.5,2,2]):
            for day,y in [('2026-10-20',1.5 if d<1 else 1.7),('2026-10-30',1.6 if d<1 else 1.8)]:
                if i==1 and day=='2026-10-30':continue
                rows.append(dict(code=str(i),rating='AAA',province='X',market='IB',type='test',tenor='1Y',y=y,dur=d,maturity='2028-01-01',side='GVN',time='10:00',date=day))
        a,v=prepare(pd.DataFrame(rows));b=cohort(v);c,s,r=compare(a,v,b,1)
        x=r[(r.stage=='S1')&(r.short=='<=1')].iloc[0]
        self.assertAlmostEqual(x.extra_loss_bp,15);self.assertAlmostEqual(x.matched_premium_bp,20)
        self.assertEqual(x.matched_short,1);self.assertEqual(x.baseline_short,2)
        self.assertEqual(c[(c.stage=='S1')&(c.bucket=='<=1')].valid_seen.iloc[0],1)
        self.assertEqual(r[(r.stage=='R1')&(r.short=='<=1')].supported_strata.iloc[0],0)
if __name__=='__main__':unittest.main()
