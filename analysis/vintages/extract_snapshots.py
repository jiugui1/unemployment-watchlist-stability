"""Optional fetch-free extraction from the regional data archives listed in snapshot_files.csv.

Supply a local directory containing the upstream annual and two-year FRED-SD ZIP files.
Install openpyxl for this optional command. No network calls. The main replication uses
the compact, pre-extracted four-month slices and does not need these full workbooks.
"""
from pathlib import Path
import csv,datetime as dt,zipfile,io,hashlib,sys
import pandas as pd
import openpyxl
root=Path(__file__).resolve().parent
folder=Path(sys.argv[1])
manifest=pd.read_csv(root/'snapshot_files.csv')
order=pd.read_csv(root/'fredsd_lags.csv').columns[3:].tolist()
first={};tables=[]
for row in manifest.sort_values("vintage").itertuples():
    with zipfile.ZipFile(folder/row.url.split('/')[-1]) as z: data=z.read(row.xlsx)
    assert hashlib.sha256(data).hexdigest()==row.sha256_xlsx
    wb=openpyxl.load_workbook(io.BytesIO(data),read_only=True,data_only=True)
    rows=wb['UR'].values;cols=list(next(rows));v=[]
    for raw in rows:
        if raw[0] is None: continue
        day=dt.datetime.strptime(raw[0],'%m/%d/%Y') if isinstance(raw[0],str) else raw[0]
        v.append([day.strftime('%Y-%m-%d')]+list(raw[1:]))
    frame=pd.DataFrame(v,columns=['date']+cols[1:]).set_index('date')[order].apply(pd.to_numeric,errors='coerce').dropna()
    wb.close()
    if not len(frame):continue
    t=frame.index[-1]
    if t in first:continue
    first[t]=row.vintage
    if '2019-10-01'<=t<='2024-11-01':
        a=frame.tail(4).copy()
        a.insert(0,'origin',t);a.insert(0,'snapshot',row.vintage);tables.append(a.reset_index())
    src=pd.read_csv(root/'preliminary.csv');s=src[src.date==t].set_index('state').loc[order,'value']
    assert all(abs(frame.iloc[-1].values-s.values)<1e-9)
assert len(first)==194
pd.testing.assert_frame_equal(pd.concat(tables,ignore_index=True),pd.read_csv(root/'fredsd_lags.csv'),check_dtype=False)
print('Verified 194 distinct latest rows and the four-month slices for both forecast horizons.')

