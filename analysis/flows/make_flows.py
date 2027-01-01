"""Rebuild frozen ACS residence-to-workplace state flow tables without external services."""
from pathlib import Path
import csv, hashlib, io, zipfile
root = Path(__file__).resolve().parent
states = 'AL AZ AR CA CO CT DE FL GA ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY'.split()
codes = '01 04 05 06 08 09 10 12 13 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 44 45 46 47 48 49 50 51 53 54 55 56'.split()
assert len(states)==len(codes)==48
idx = dict(zip(codes,range(len(states))))
inputs = [
 ('net2015.zip','flows.csv','ade5415c2624276b91c3805aaac33768f466769ef06cdffe5f3cc7c2aa7b5a78', 3220,137806,144550912),
 ('net2010.zip','flows0610.csv','ae92f7b205fa000e9f9fbb9be8dd5761aebd0eb3e62061e9239c1b7ca32b563d',3224,132019,140244578),
]
for src,dest,sha,n_expected,e_expected,all_expected in inputs:
    data = (root/src).read_bytes()
    assert hashlib.sha256(data).hexdigest()==sha
    excluded = {'02','11','15','72'} | ({'60','66','69'} if src=='net2010.zip' else set())
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        def rows(name):
            return csv.reader(io.StringIO(z.read(name+'.csv').decode('utf8')))
        nodes,edges=rows('nodes'),rows('edges')
        assert [x.strip() for x in next(nodes)]==['# index','name','state','fips']
        assert [x.strip() for x in next(edges)]==['# source','target','weight','moe']
        fips = {i:f for i,county,state,f in nodes}
        assert len(fips)==len(set(fips.values()))==n_expected
        assert {f[:2] for f in fips.values()}==set(codes)|excluded and all(len(f)==5 for f in fips.values())
        counts = [[0]*48 for i in states]
        seen=set()
        total,removed,kept=0,0,0
        control = ({('06037','06059'):185878} if src=='net2015.zip' else
                   {('36047','36061'):391008, ('36081','36061'):370243,
                    ('36005','36061'):191620, ('06037','06059'):181744, ('06059','06037'):178681})
        for a,b,n,moe in edges:
            assert (a,b) not in seen
            seen.add((a,b))
            n=int(n)
            assert n>0
            total+=n
            pair=(fips[a],fips[b])
            if pair in control:
                reference=control.pop(pair)
                assert n==reference
            i,j=fips[a][:2],fips[b][:2]
            if i in excluded or j in excluded:
                removed+=n
                continue
            counts[idx[i]][idx[j]]+=n
            kept+=1
        assert not control
        assert total==all_expected and len(seen)==e_expected
        retained=sum(map(sum,counts))
        within=sum(row[i] for i,row in enumerate(counts))
        assert retained+removed==total
        assert all(sum(row)>row[i]>0 for i,row in enumerate(counts))
        print(src,'nodes',len(fips),'county pairs',len(seen),'retained pairs',kept)
        print('Total workers',total,'excluded',removed,'retained',retained,'within-state',within,'interstate',retained-within)
        print('Nonzero directed interstate pairs',sum(x>0 for row in counts for x in row)-48)
        with (root/dest).open('w',newline='',encoding='utf8') as out:
            writer=csv.writer(out,lineterminator='\n')
            writer.writerow(['residence']+states)
            writer.writerows([s]+row for s,row in zip(states,counts))
        print('Output',dest,hashlib.sha256((root/dest).read_bytes()).hexdigest())

