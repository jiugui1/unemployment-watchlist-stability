"""Optional old fixed-graph sensitivity. Read the Foote/Kutzbach/Vilhuber Census 1990 extract."""
from pathlib import Path
import hashlib
import pandas as pd
root=Path(__file__).resolve().parent
src=root/'flows1990.dta'
assert hashlib.sha256(src.read_bytes()).hexdigest()=='37b7812c591e5e1ba5dba46dc1f890c5206ba7bd9168bb86c7cd8fbc6bfab5b9'
states='AL AZ AR CA CO CT DE FL GA ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY'.split()
codes='01 04 05 06 08 09 10 12 13 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 44 45 46 47 48 49 50 51 53 54 55 56'.split()
d=pd.read_stata(src)
assert d.shape==(216659,3) and not d.isna().any().any()
assert d.jobsflow.ge(0).all() and (d.jobsflow==d.jobsflow.astype('int64')).all()
d.jobsflow=d.jobsflow.astype('int64')
assert d.jobsflow.sum()==115006145
for k in ['home_cty','work_cty']:
    assert d[k].str.len().eq(5).all()
d['home']=d.home_cty.str[:2]
d['work']=d.work_cty.str[:2]
# New England was reported at minor civil division level in the Census file.
# Equal five-digit identifiers can describe distinct source records. Sum all of them.
ne={'09','23','25','33','44','50'}
dup=d.duplicated(['home_cty','work_cty'])
assert dup.sum()==63986 and ((d.home.isin(ne)|d.work.isin(ne))|~dup).all()
a=d.groupby(['home','work']).jobsflow.sum().unstack(fill_value=0).loc[codes,codes]
a.index=pd.Index(states,name='residence')
a.columns=states
a.to_csv(root/'flows1990.csv',lineterminator='\n')
total=a.to_numpy().sum()
within=a.to_numpy().trace()
assert (a.sum(axis=1)>a.to_numpy().diagonal()).all()
print('Census 1990, extracted worker records',len(d),'workers',d.jobsflow.sum())
print('Retained',total,'within-state',within,'interstate',total-within,'nonzero directed interstate pairs',(a.to_numpy()>0).sum()-48)
print('flows1990.csv',hashlib.sha256((root/'flows1990.csv').read_bytes()).hexdigest())

