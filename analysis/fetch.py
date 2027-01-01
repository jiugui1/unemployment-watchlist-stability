"""Optional network refresh. For a full replication use the frozen raw/ snapshot."""
import requests,concurrent.futures,time
from pathlib import Path
import argparse
p=argparse.ArgumentParser()
p.add_argument('--folder',default='refreshed')
p.add_argument('--suffix',default='UR,URN')
args=p.parse_args()
root=Path(args.folder)
root.mkdir(exist_ok=True,parents=True)
states='AL AZ AR CA CO CT DE FL GA ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY'.split()
def get(k):
 path=root/(k+'.csv')
 if path.is_file():return
 u='https://fred.stlouisfed.org/graph/fredgraph.csv?id='+k
 for i in range(2):
  try:
   r=requests.get(u,timeout=28)
   if r.ok and k.encode() in r.content[:45] and len(r.content)>5500:
    path.write_bytes(r.content)
    time.sleep(.4)
    return
  except requests.RequestException:pass
  time.sleep(1+i)
 print('Missing',k,flush=True)
with concurrent.futures.ThreadPoolExecutor(4) as pool:list(pool.map(get,[k+s for s in args.suffix.split(',') for k in states]))
print(len(list(root.glob('*.csv'))))

