"""Verify the 2003-24 BLS panel from the frozen excerpts. Use --raw for optional source re-extraction."""
from pathlib import Path
from datetime import date
from urllib.request import urlopen
from collections import Counter
import csv,re,json,hashlib,gzip,argparse,time
root=Path(__file__).resolve().parent
names='Alabama|Arizona|Arkansas|California|Colorado|Connecticut|Delaware|Florida|Georgia|Idaho|Illinois|Indiana|Iowa|Kansas|Kentucky|Louisiana|Maine|Maryland|Massachusetts|Michigan|Minnesota|Mississippi|Missouri|Montana|Nebraska|Nevada|New Hampshire|New Jersey|New Mexico|New York|North Carolina|North Dakota|Ohio|Oklahoma|Oregon|Pennsylvania|Rhode Island|South Carolina|South Dakota|Tennessee|Texas|Utah|Vermont|Virginia|Washington|West Virginia|Wisconsin|Wyoming'.split('|')
codes='AL AZ AR CA CO CT DE FL GA ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY'.split()
assert len(names)==len(codes)==48
def norm(s):return ' '.join(s.replace('|',' ').replace('_',' ').replace('ﬂ','fl').replace('ﬁ','fi').replace('…','.').split())

months='- January February March April May June July August September October November December'.split()
def read_csv(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def extract(folder,m):
    """Read the rate table and release date from one hash-verified publisher file."""
    f=folder/m['filename']
    assert hashlib.sha256(f.read_bytes()).hexdigest()==m['sha256'],('Hash mismatch',f.name)
    if f.suffix=='.pdf':
        import pymupdf
        with pymupdf.open(f) as doc:
            heading=norm(doc[0].get_text())
            t=norm(doc[int(m['page'])-1].get_text())
    else:
        t=norm(f.read_text(encoding='latin1'))
        heading=t[:2600]
    mo=date.fromisoformat(m['date'])
    rd=date.fromisoformat(m['release_date'])
    r=re.search(months[rd.month]+r'\s+'+str(rd.day)+r',\s*'+str(rd.year),heading,re.I)
    k=re.search(r'UNEMPLOYMENT[\s\W]+('+months[mo.month]+r'\s+'+str(mo.year)+r')\b',heading,re.I)
    assert r and k,f.name
    key=r'Table '+m['table']+r'\.? Civilian labor force and unemployment by state(?: and selected areas?)?,? seasonally adjusted'
    candidates=[q.start() for q in re.finditer(key,t,re.I) if 'Alabama' in t[q.end():q.end()+660]]
    assert len(candidates)==1,(f.name,candidates)
    t=t[candidates[0]:]
    header=t.split('Alabama')[0].strip()
    if f.name=='laus_20130329.pdf':
        # In this PDF only, the three rightmost column labels occur at the end of the text layer.
        assert t.endswith('Feb. 2013p Feb. 2013p Feb. 2013p')
        header+=' [end of text layer] Feb. 2013p Feb. 2013p Feb. 2013p'
    data={}
    for code,st in zip(codes,names):
        field=re.search(r'\b'+st+r'(?:\s*\.)+\s*' +12*r'(c?[\d,]+(?:\.\d+)?)\s*',t)
        assert field is not None,(f.name,st)
        data[code]=field[0].strip()
    return dict(filename=f.name,printed_release=r[0],printed_month=k[1],header=header,rows=data)

def reconstruct(manifest,evidence):
    assert len(manifest)==len(evidence)==263
    for field in ('date','release_date','filename','sha256'):assert len(set(m[field] for m in manifest))==263
    out=[]
    for m,z in zip(manifest,evidence,strict=True):
        mo=date.fromisoformat(m['date'])
        rd=date.fromisoformat(m['release_date'])
        fn=m['filename']
        assert fn==z['filename'] and m['url']=='https://fraser.stlouisfed.org/files/docs/releases/laus/'+fn
        assert rd.strftime('%Y%m%d') in fn and 0<(rd-mo).days<88
        assert z['printed_month'].lower()==months[mo.month].lower()+' '+str(mo.year)
        assert z['printed_release'].lower().replace(' ','')==(months[rd.month]+str(rd.day)+','+str(rd.year)).lower()
        assert m['table']==('3' if mo.year<2017 else '1')
        header=z['header']
        assert header.lower().startswith('table '+m['table']+'. civilian labor force and unemployment by state')
        assert 'not seasonally adjusted' not in header.lower() and 'seasonally adjusted' in header.lower()
        assert header.count(str(mo.year))>=3 and header.lower().count(months[mo.month][:3].lower())>=3
        flag='p' if re.search(str(mo.year)+r'\s*p\b',header,re.I) else 'current_column'
        assert (flag=='current_column')==(mo.year in (2006,2007))
        assert set(z['rows'])==set(codes)
        for code,st in zip(codes,names):
            line=z['rows'][code]
            assert line.startswith(st) and line[len(st):].lstrip().startswith('.')
            ss=line.split()[-12:]
            assert all(re.fullmatch(r'c?[\d,]+(?:\.\d+)?',v) for v in ss)
            x=[float(v.removeprefix('c').replace(',','')) for v in ss]
            assert all(0<v<40 for v in x[-4:])
            for j in (2,3):
                # Printed counts in rounded thousands cannot recover exact rates.
                assert abs(x[4+j]/x[j]*100-x[8+j])<0.07,(fn,st)
            out.append([str(mo),code,str(x[-1]),str(rd),flag,fn])
            if mo==date(2013,10,1):
                assert rd==date(2013,11,22) and 'Sept.' in header
                out.append(['2013-09-01',code,str(x[-2]),str(rd),'no_p_release_first_public_final',fn])
    assert len(out)==12672
    assert {(x[0],x[1]) for x in out}=={(str(date(y,m,1)),c) for y in range(2003,2025) for m in range(1,13) for c in codes}
    out.sort()
    assert all(a[3]<=b[3] for a,b in zip(out,out[1:]))
    return out

def fredsd_compare(path,panel):
    """Optional check against distinct latest complete FRED-SD observations."""
    import pandas as pd
    p=pd.DataFrame(panel).pivot(index=0,columns=1,values=2).astype(float)
    seen=set()
    for f in sorted(path.glob('????-??.csv')):
        if not '2007-06'<=f.stem<='2025-01':continue
        frame=pd.read_csv(f,index_col='date')[p.columns].dropna()
        if frame.empty:continue
        stamp=frame.index[-1]
        if stamp in p.index and stamp not in seen:
            assert (p.loc[stamp]-frame.loc[stamp]).abs().max()<1.e-10,stamp
            seen.add(stamp)
    print('FRED-SD cross-check',len(seen),'distinct final complete rows,',48*len(seen),'matched rates.')

def audit():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--write',type=Path)
    ap.add_argument('--fredsd',type=Path)
    orig=ap.add_mutually_exclusive_group()
    orig.add_argument('--raw',type=Path)
    orig.add_argument('--download',type=Path)
    a=ap.parse_args()
    manifest=read_csv(root/'sources.csv')
    with gzip.open(root/'evidence.jsonl.gz','rt',encoding='utf-8') as f:
        evidence=[json.loads(row) for row in f]
    if a.download:
        a.download.mkdir(exist_ok=True,parents=True)
        for m in manifest:
            dest=a.download/m['filename']
            assert m['url']=='https://fraser.stlouisfed.org/files/docs/releases/laus/'+dest.name
            if dest.is_file():continue
            with urlopen(m['url'],timeout=45) as stream:body=stream.read()
            assert hashlib.sha256(body).hexdigest()==m['sha256']
            dest.write_bytes(body)
            time.sleep(1)
    if a.raw or a.download:
        for m,z in zip(manifest,evidence,strict=True):
            assert z==extract(a.raw or a.download,m),m['filename']
        print('Original hashes, page headings and source rows verified.')
    panel=reconstruct(manifest,evidence)
    cols=['date','state','value','release_date','flag','filename']
    assert [dict(zip(cols,row)) for row in panel]==read_csv(root/'preliminary.csv')
    if a.write:
        with a.write.open('x',encoding='utf-8',newline='') as f:
            w=csv.writer(f)
            w.writerow(cols)
            w.writerows(panel)
    if a.fredsd:fredsd_compare(a.fredsd,panel)
    print('PASS.',len(panel),'state-months across 264 target months,',len(manifest),'BLS bulletins.')
    print(dict(Counter(z[4] for z in panel)))
if __name__=='__main__':audit()

