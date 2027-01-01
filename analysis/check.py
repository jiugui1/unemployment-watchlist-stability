"""Independent numerical audit. Run python -B check.py after producing the tables.

Reads frozen files only. Does not import or execute the generating programs.
The geographic weights follow from the vertices of the archived polygons.
Except for the tree implementation, fitting and interval checks use distinct
computations from those in the original scripts.
"""
import csv
import json
import os
import struct
from pathlib import Path

for key in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd
from scipy.linalg import lstsq
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

HOME = Path(__file__).resolve().parent
OUT = HOME / "results"
LOG = []
N = 48
MONTHS = pd.period_range("2005-01", "2024-12", freq="M")
STAMP = MONTHS.to_timestamp().strftime("%Y-%m-%d")


def note(s):
    print(s, flush=True)
    LOG.append(s)


def read(name):
    return pd.read_csv(OUT / (name + ".csv"))


def same(got, expected, err=2e-9):
    np.testing.assert_allclose(np.asarray(got, dtype=float),
                               np.asarray(expected, dtype=float), atol=err, rtol=err)


def geography():
    """Match shapefile record IDs to DBF rows before sorting by state FIPS."""
    dbf = (HOME / "us48.dbf").read_bytes()
    n, start, width = struct.unpack_from("<IHH", dbf, 4)
    assert n == N
    fields = [struct.unpack_from("<11s5xB", dbf, i) for i in range(32, start-1, 32)]
    rows = []
    for i in range(n):
        p = start + i * width
        assert dbf[p] == 32
        row = {}
        p += 1
        for key, size in fields:
            row[key.rstrip(b"\0").decode()] = dbf[p:p+size].decode().strip()
            p += size
        rows.append(row)
    shp = (HOME / "us48.shp").read_bytes()
    p = 100
    while p < len(shp):
        i, words = struct.unpack_from(">ii", shp, p)
        p += 8
        kind, parts, count = struct.unpack_from("<i32xii", shp, p)
        assert kind == 5 and "points" not in rows[i-1]
        pos = p + 44 + 4 * parts
        rows[i-1]["points"] = set(struct.iter_unpack("<dd", shp[pos:pos+16*count]))
        p += 2 * words
    rows.sort(key=lambda r: int(r["STATE_FIPS"]))
    states = [r["STATE_ABBR"] for r in rows]
    regions = "N Eng|Mid Atl|E N Cen|W N Cen|S Atl|E S Cen|W S Cen|Mtn|Pacific".split("|")
    div = np.array([regions.index(r["SUB_REGION"])+1 for r in rows])
    common = np.array([[len(i["points"] & j["points"]) for j in rows] for i in rows])
    np.fill_diagonal(common, 0)
    adj = common > 0
    graph = read("graph")
    assert states == graph.state.tolist() and len(set(states)) == N
    same(graph.division, div)
    same(graph.degree, adj.sum(1))
    gal = iter(map(int, (HOME / "states48.gal").read_text().split()))
    assert next(gal) == N
    for i in range(N):
        assert next(gal) == i
        ids = {next(gal) for _ in range(next(gal))}
        assert ids == set(np.flatnonzero(adj[i]))
        assert {states[j] for j in ids} == set(graph.neighbors[i].split())
    assert next(gal, None) is None
    contacts = [states[i]+"-"+states[j] for i,j in zip(*np.where(np.triu(common)==1))]
    note(f"Map verified against polygon vertices, GAL, DBF divisions and graph.csv. "
         f"{N} states, {adj.sum()//2} undirected edges, point contacts {', '.join(contacts)}.")
    return states, div, adj / adj.sum(1, keepdims=True)


def panel(series, states):
    periods = pd.period_range("1976-01", "2024-12", freq="M")
    dates = list(periods.to_timestamp().strftime("%Y-%m-%d"))
    values = []
    for state in states:
        key = state + ("UR" if series == "SA" else "URN")
        with (HOME / "raw" / (key + ".csv")).open(encoding="utf-8-sig") as f:
            reader = csv.reader(f)
            assert next(reader) == ["observation_date", key]
            data = [(date,float(v)) for date,v in reader if dates[0] <= date <= dates[-1]]
        assert [d for d,v in data] == dates
        values.append([v for d,v in data])
    u = np.asarray(values).T
    assert u.shape == (588,N) and np.all((u>=0) & (u<=100))
    same(u * 10, np.rint(u * 10), 1e-13)
    if series == "NSA":
        periods, u = periods[12:], u[12:] - u[:-12]
    return periods, u


def design(periods, u, h, div, W):
    target = pd.period_range(periods[0]+3+h, periods[-1], freq="M")
    t = periods.get_indexer(target-h)
    assert t.min() == 3 and np.all(periods[t+h] == target)
    y = u[t+h]-u[t]
    # The independent design uses integer tenths to eliminate arithmetic noise in ties.
    tenth = np.rint(u*10).astype(int)
    x = np.stack([tenth[t-j]-tenth[t-j-1] for j in range(3)], axis=2)
    common = (x.sum(1,keepdims=True)-x)/(N-1)
    regional = np.empty_like(x, dtype=float)
    geographic = np.empty_like(y)
    for i in range(N):
        region = np.where(div==div[i])[0]
        regional[:,i] = x[:,region[region!=i]].mean(1)
        geographic[:,i] = x[:,W[i]>0,0].mean(1)
    own = np.ones_like(y)
    X = np.dstack((own, x/10, common/10, regional/10, geographic/10))
    same(y, (tenth[t+h]-tenth[t])/10, 1e-13)
    # Preserve the original floating representation for the tree's histogram bins.
    lag = np.stack([u[t-j]-u[t-j-1] for j in range(3)], axis=2)
    C = (~np.eye(N,dtype=bool))/(N-1)
    R = (div[:,None] == div[None,:]) & ~np.eye(N,dtype=bool)
    R = R / R.sum(1,keepdims=True)
    tree = np.dstack((own,lag,C@lag,R@lag,lag[:,:,0].copy()@W.T))
    same(X, tree, 1e-13)
    return target, X, tree, y


def fit(X, y):
    z = X.reshape(-1,X.shape[-1])
    b, _, rank, _ = lstsq(z, y.ravel(), lapack_driver="gelsy")
    assert rank == z.shape[1]
    return b


def rms(x):
    return np.sqrt(np.mean(x*x))


def replay(series, h, states, target, X, tree, y):
    table = read(series+str(h))
    assert list(table.date) == list(np.repeat(STAMP,N))
    assert list(table.state) == states * len(MONTHS)
    historical = read("fits").set_index(["series","h","year"])
    if series == "SA":
        refits = read("refits"+str(h)).set_index(["year","branch"])
    batches = []
    audits = []
    for year in range(2005,2025):
        origin = pd.Period(str(year)+"-01",freq="M") - h
        train = target <= origin
        test = target.year == year
        assert test.sum()==12 and max(target[train])==min(target[test]-h)
        assert not (train & test).any()
        f, v, a = X[train], X[test], y[train]
        p = {"target":y[test],"P":np.zeros_like(y[test])}
        for name,cols in {"L":range(4),"C":range(7),"D":range(10),
                          "S":[*range(7),10],"G":range(11)}.items():
            b = fit(f[:,:,cols],a)
            p[name] = v[:,:,cols] @ b
        p["A"] = np.column_stack([v[:,i,:4] @ fit(f[:,i,:4],a[:,i]) for i in range(N)])
        psi = fit(f[:,:,:10],f[:,:,10])
        p["z"] = v[:,:,10] - v[:,:,:10]@psi
        train_sd = rms(f[:,:,10] - f[:,:,:10]@psi)
        same(p["G"], p["D"]+b[-1]*p["z"], 1e-11)
        row = historical.loc[(series,h,year)]
        assert row.last_train == str(origin.start_time.date())
        same([row.n_train,row.b,row.common,row.division,row.train_sd],
             [a.size,b[-1],b[4],b[7],train_sd])
        if series=="SA":
            for m,w in [("B",10),("BG",11)]:
                model = HistGradientBoostingRegressor(random_state=81,early_stopping=False,
                    learning_rate=.06,max_leaf_nodes=12,min_samples_leaf=50,
                    l2_regularization=1,max_iter=80)
                model.fit(tree[train,:,:w].reshape(-1,w),a.ravel())
                p[m] = model.predict(tree[test,:,:w].reshape(-1,w)).reshape(12,N)
            for branch, keep in {"base":train, "omit_targets":train & ~np.isin(target.year,[2020,2021]),
                    "omit_history":train & ~np.isin(target.year,[2020,2021,2022]),
                    "recent":train & (target>origin-120)}.items():
                g = fit(X[keep], y[keep])
                d = fit(X[keep,:,:10], y[keep])
                same([g[-1], rms(y[test]-v@g), rms(y[test]-v[:,:,:10]@d)],
                     refits.loc[(year,branch),["slope","G","D"]])
        audits.append((train,test))
        batches.append(p)
    p = {key:np.concatenate([parts[key] for parts in batches]) for key in batches[0]}
    assert set(table) == set(p)|{"date","state"}
    peak = 0.
    for key, arr in p.items():
        saved = table[key].to_numpy().reshape(240,N)
        same(arr,saved)
        peak = max(peak,np.abs(arr-saved).max())
    note(f"{series}, h={h}. Verified all {len(p)-2} forecasts and residualized signal for "
         f"{p['target'].size:,} state-months. Maximum absolute discrepancy {peak:.3g}. "
         f"First training targets {target[0]} to {target[audits[0][0]][-1]} "
         f"({audits[0][0].sum()*N:,} rows). Last cutoff {target[audits[-1][0]][-1]}.")
    return p, audits

def quadratic(r, z):
    # Fit the scalar loss polynomial from three direct trial losses.
    m = np.mean(r*r)
    left, right = [np.mean((r-u*z)**2) for u in (-1., 1.)]
    a = .5*(left+right)-m
    b = (left-right)/(4*a)
    low = np.mean((r-b*z)**2)
    assert a>0 and low>0
    return a, b, low, 100*(m/low-1)


def checks(series, h, p, states):
    yy = MONTHS.year
    masks = dict(all=yy>0,early=yy<2020,shock=(yy>=2020)&(yy<=2021),
                 late=yy>=2022,other=(yy<2020)|(yy>2021))
    masks.update({str(v):yy==v for v in range(2005,2025)})
    errors = read("errors").set_index(["series","h","period","model"])
    profile = read("profile").set_index(["series","h","period"])
    y = p["target"]
    e = {name:y-pred for name,pred in p.items() if name not in ("target","z")}
    z, r = p["z"], e["D"]
    for name, idx in masks.items():
        for m,res in e.items():
            u = res[idx]
            same(errors.loc[(series,h,name,m)], [u.size, rms(u),np.abs(u).mean(),rms(u)**2])
        a,b,l,g = quadratic(r[idx],z[idx])
        same(profile.loc[(series,h,name)],[a,b,l,g,np.sqrt(.01*l/a),np.sqrt(.001*l/a)])
    if series!="SA":
        return
    cf = read("states").set_index(["h","state"])
    for i,st in enumerate(states):
        u,v = e["G"][:,i],r[:,i]
        same(cf.loc[(h,st)], [rms(u)-rms(v),np.mean(abs(u)-abs(v)),np.mean(abs(u)<abs(v))])
    omit = read("delete_year").set_index(["h","omit"])
    for year in range(2005,2025):
        sel = yy!=year
        u,v = e["G"][sel],r[sel]
        same(omit.loc[(h,year)], [rms(u)-rms(v),np.mean(abs(u)-abs(v)),quadratic(v,z[sel])[-1]])
    # Preaggregate losses in circular runs, then randomly index whole runs.
    boot = read("blocks")
    assert len(boot)==72
    for L in (6,12,24):
        start = np.random.default_rng(1700+L+h).choice(240,(4000,240//L))
        for metric in ("RMSE","MAE"):
            allvals = {}
            agg = np.sqrt if metric=="RMSE" else np.asarray
            for m,u in e.items():
                v = (u*u if metric=="RMSE" else abs(u)).mean(1)
                runs = sum(np.roll(v,-j) for j in range(L))/L
                allvals[m] = agg(np.r_[v.mean(), runs[start].mean(1)])
            for row in boot[(boot.h==h)&(boot.L==L)&(boot.metric==metric)].itertuples():
                first,second = row.contrast.split("-")
                delta = allvals[first] - allvals[second]
                lo,hi = np.percentile(delta[1:],[2.5,97.5])
                same([row.delta,row.lo,row.hi],[delta[0],lo,hi])
                if L==12 and row.contrast=="G-D":
                    note(f"  4,000 paired resamples of 20 circular 12-month blocks, G minus D {metric} "
                         f"{delta[0]:.9f}, percentile interval [{lo:.9f}, {hi:.9f}].")
    inf = read("influence"+str(h))
    assert list(inf.month) == list(STAMP)
    fits = read("fits")
    sd = np.repeat(fits[(fits.series=="SA")&(fits.h==h)].train_sd.values,12)
    ss = np.sum(z*z,1)
    cap = np.minimum(1,sd**2*N/ss)
    minus = [quadratic(r[MONTHS!=i],z[MONTHS!=i])[1] for i in MONTHS]
    same(inf.iloc[:,1:], np.column_stack((ss,np.sum(z*r,1),np.sum(r*r,1),
                                         ss/ss.sum(),minus,cap)))
    sens = read("sensitivity"+str(h)).set_index("case")
    for name,w in {"unweighted":np.ones(len(yy)),"no_max_z":ss<ss.max(),
                   "no_2020":yy!=2020,"no_2020_21":masks["other"],
                   "cap":cap,"uniform_signal":1/ss}.items():
        wt = np.sqrt(w[:,None])
        a,b,l,g = quadratic(wt*r,wt*z)
        u = ss*w/np.sum(ss*w)
        same(sens.loc[name],[h,b,g,np.sqrt(.01*l/a),u.max(),1/np.sum(u*u)])
    note(f"  Largest z-squared share {100*ss.max()/ss.sum():.3f}% in {MONTHS[ss.argmax()]}. "
         f"Checked pooled, year, period, state, deletion, leverage, and alternative-weight summaries.")


def slots(scores,k):
    # Share the remaining slots equally among states with identical rounded scores.
    q = np.round(scores,9)
    cutoff = np.partition(q,-k,axis=-1)[...,-k,None]
    lost = np.sum(q<cutoff,axis=-1,keepdims=True)
    eq = q==cutoff
    count = eq.sum(axis=-1,keepdims=True)
    weights = np.where(eq,1.-(N-k-lost)/count,q>cutoff)
    same(weights.sum(-1),np.full(weights.shape[:-1],k))
    return weights


def displaced(left,right,k):
    return k-np.minimum(left,right).sum(-1)


def critical(center,Z,k):
    # Locate the first ordering reversal on each side via bisection.
    # This uses continuous affine scores, before finite-precision tie handling.
    order = np.argsort(-center,axis=1,kind="stable")
    u = np.take_along_axis(center,order,axis=1)
    v = np.take_along_axis(Z,order,axis=1)
    def reversal(t):
        def hit(sign):
            trial = u + sign*t[:,None]*v
            return trial[:,:k].min(1) < trial[:,k:].max(1)
        return hit(1)|hit(-1)
    hi = np.ones(len(u))
    for _ in range(30):
        hit = reversal(hi)
        if hit.all():
            break
        hi[~hit] *= 2
    assert reversal(hi).all()
    lo = np.zeros_like(hi)
    for _ in range(60):
        t = (lo+hi)/2
        bad = reversal(t)
        hi[bad] = t[bad]
        lo[~bad] = t[~bad]
    return hi, u[:,k-1]-u[:,k]


def rankings(h, p, states):
    lists = read("lists"+str(h))
    y, z, d = p["target"],p["z"],p["D"]
    review = read("review"+str(h))
    for k in (3,5,10):
        best = (slots(y,k)*y).sum(1)/k
        for m in ("P","L","C","D","G","B","BG"):
            alloc = slots(p[m],k)
            obs = review[(review.k==k)&(review.model==m)]
            assert list(obs.month)==list(STAMP)
            avg = (alloc*y).sum(1)/k
            same(obs.iloc[:,3:], np.column_stack((displaced(alloc,slots(d,k),k),avg,best-avg)))
    for row in lists.itertuples():
        sel = {"all":MONTHS.year>0,"early":MONTHS.year<2020,
               "other":~np.isin(MONTHS.year,[2020,2021])}[row.period]
        a,b,l,_ = quadratic((y-d)[sel],z[sel])
        q = np.sqrt(row.budget*l/a)
        left,right = [slots(d[sel]+t*z[sel],row.k) for t in (b-q,b+q)]
        diff = displaced(left,right,row.k)
        same([row.lo,row.hi,row.months,row.n_switch,row.avg_replaced],
             [b-q,b+q,sel.sum(),sum(diff>1e-8),diff.mean()])
    cutoff = pd.Period("2020-01") - h
    train, test = MONTHS<=cutoff, MONTHS>=pd.Period("2020-01")
    assert train.sum()==181-h and test.sum()==60 and ~(train&test).any()
    rank, radii, shares = map(read,["rank","radii","slots"])
    trans, bymonth, detail = map(read,["transfer","transfer_months","transfer_lists"])
    assert len(rank)==2160 and len(radii)==720 and len(shares)==11520
    Y,Z = y[test],z[test]
    for base in ("D","B"):
        a,b,l,_ = quadratic((y-p[base])[train],z[train])
        F = p[base][test]
        mid = F+b*Z
        for k in (3,5,10):
            distance,margin = critical(mid,Z,k)
            ep = 100*a*distance**2/l
            cert = radii[(radii.h==h)&(radii.base==base)&(radii.k==k)]
            assert list(cert.date)==list(STAMP[test])
            same(cert.iloc[:,4:],np.column_stack((ep,margin)),2e-7)
            for tol in (.0001,.001,.01):
                # Recover both endpoints from the two roots of the MSE equation.
                lo,hi = np.sort(np.roots([a,-2*a*b,a*b*b-tol*l]))
                for endpoint in (lo,hi):
                    same(np.mean((y[train]-p[base][train]-endpoint*z[train])**2), (1+tol)*l)
                L,H = F+lo*Z, F+hi*Z
                left,right = slots(L,k),slots(H,k)
                diff = displaced(left,right,k)
                assert np.array_equal(diff>1e-8,ep<100*tol)
                le,ri,oracle = [(s*Y).sum(1)/k for s in (left,right,slots(Y,k))]
                mse = [np.mean((f-Y)**2,axis=1) for f in (L,H,mid)]
                obs = rank[(rank.h==h)&(rank.base==base)&(rank.k==k)&(rank.tol==tol)]
                assert list(obs.date)==list(STAMP[test])
                same(obs.epsilon_percent,ep,2e-7)
                same(obs.iloc[:,6:], np.column_stack((diff,le,ri,oracle,le-ri,
                     np.tile([b,hi-b,lo,hi],(60,1)),*mse)))
                if k==5 and tol==.001:
                    rows = shares[(shares.h==h)&(shares.base==base)]
                    assert list(rows.date)==list(np.repeat(STAMP[test],N))
                    assert list(rows.state)==states*60
                    same(rows.iloc[:,4:], np.column_stack((left.ravel(),right.ravel(),Y.ravel())))
                    n_ties = [int(np.any((s>0)&(s<1),axis=1).sum()) for s in (left,right)]
                    note(f"  h={h}, {base}+beta*z. Calibration to {cutoff} ({train.sum()} months), "
                         f"0.1% MSE band [{lo:.8f}, {hi:.8f}]. "
                         f"Changed {sum(diff>1e-8)}/60 months, {diff.mean():.6f} slots per month. "
                         f"Boundary ties L/H {n_ties[0]}/{n_ties[1]}. "
                         f"Median critical budget {np.median(ep):.6f}%. "
                         f"Holdout MSE difference H vs L {100*(mse[1].mean()/mse[0].mean()-1):.4f}%. "
                         f"Mean absolute difference in realized list averages {np.mean(abs(le-ri)):.6f} pp.")
                    if base=="D":
                        rows = detail[detail.h==h]
                        assert list(rows.state)==states*60
                        assert list(rows.date)==list(np.repeat(STAMP[test],N))
                        same(rows.iloc[:,3:], np.column_stack([x.ravel() for x in (L,H,Y,left,right)]))
                if base=="D":
                    sel = bymonth[(bymonth.h==h)&(bymonth.k==k)&(bymonth.budget==tol)]
                    assert list(sel.date)==list(STAMP[test])
                    same(sel.iloc[:,4:],np.column_stack((np.tile([lo,hi],(60,1)),diff,le,ri,
                                                       np.sqrt(mse[0]),np.sqrt(mse[1]))))
                    for window,m in {"all":slice(None),"crisis":slice(24),"later":slice(24,None)}.items():
                        s = trans[(trans.h==h)&(trans.k==k)&(trans.budget==tol)&(trans.window==window)]
                        same(s.iloc[0,4:],[lo,hi,len(diff[m]),sum(diff[m]>1e-8),diff[m].mean(),
                             rms(L[m]-Y[m]),rms(H[m]-Y[m]),le[m].mean(),ri[m].mean()])


def permutations(div, W):
    random = np.random.default_rng(91287)
    indices = np.tile(np.arange(N),(999,1))
    for row in indices[1:500]:
        row[:] = random.permutation(N)
    for row in indices[500:]:
        for g in np.unique(div):
            row[div==g] = random.permutation(row[div==g])
    assert np.all(div[indices[500:]]==div)
    assert np.all(np.sort(indices,axis=1)==np.arange(N))
    return indices, W[indices[:,:,None],indices[:,None,:]]


def graph_checks(h, X, y, audits, p, div, W):
    # Refitting all 998 maps via full (11 x 11) sufficient statistics.
    # Each map's additional column is a contraction with that map's weights.
    perm, maps = permutations(div,W)
    null = read("placebos")
    assert len(null)==1996
    saved = null[null.h==h].sort_values("rep")
    assert list(saved.kind)==["free"]*499+["within"]*499
    assert list(saved.rep)==list(range(1,999))
    assert np.array_equal(perm[1:],np.array([list(map(int,s.split())) for s in saved.order]))
    m = len(maps)
    weights = maps.reshape(m,N*N)
    squared = (maps.transpose(0,2,1) @ maps).reshape(m,N*N)
    err = np.zeros((m,2))
    if h==1:
        signal = np.empty((m,len(MONTHS),N))
    for i,(train,test) in enumerate(audits):
        f = X[train,:,:10]
        v = X[test,:,:10].reshape(-1,10)
        x = f[:,:,1].copy()
        w = y[train]
        design_flat = f.reshape(-1,10)
        normal = np.empty((m,11,11))
        normal[:,:10,:10] = design_flat.T @ design_flat
        moments = (f.reshape(len(x),-1).T@x).reshape(N,10,N)
        cross = weights @ moments.transpose(1,0,2).reshape(10,N*N).T
        normal[:,10,:10] = normal[:,:10,10] = cross
        normal[:,10,10] = squared @ (x.T@x).ravel()
        dep = np.empty((m,11))
        dep[:,:10] = design_flat.T @ w.ravel()
        dep[:,10] = weights @ (w.T@x).ravel()
        coef = np.linalg.solve(normal,dep[:,:,None])[:,:,0]
        add = (X[test,:,1] @ maps.transpose(0,2,1)).reshape(m,-1)
        pred = coef[:,:10]@v.T + add*coef[:,10,None]
        same(pred[0],p["G"][12*i:12*i+12].ravel())
        if i in (0,15,19):
            for j in (1,499,500,998):
                independent = fit(np.column_stack((design_flat,(x@maps[j].T).ravel())),w)
                same(coef[j],independent)
        e = pred-y[test].ravel()
        err[:,0] += (e**2).sum(1)
        err[:,1] += abs(e).sum(1)
        if h==1:
            psi = np.linalg.solve(normal[0,:10,:10],cross.T)
            signal[:,i*12:i*12+12] = (add-psi.T@v.T).reshape(m,12,N)
    err /= p["target"].size
    err[:,0] = np.sqrt(err[:,0])
    same(saved[["rmse","mae"]],err[1:])
    for label,idx in (("free",slice(1,500)),("within",slice(500,None))):
        better = (err[idx]<err[0]).sum(0)
        note(f"  h={h}, {label}. {better[0]}/499 maps with lower RMSE and "
             f"{better[1]}/499 with lower MAE than the observed map.")
    if h!=1:
        return
    same(signal[0],p["z"])
    tab = read("null_lists")
    assert len(tab)==2*m
    train = signal[:,:180].reshape(m,-1)
    z = signal[:,180:]
    ytest = p["target"][180:]
    for name in ("D","B"):
        ans = tab[tab.base==name].sort_values("draw")
        assert list(ans.draw)==list(range(m))
        assert list(ans.type)==["observed"]+list(saved.kind)
        r = (p["target"]-p[name])[:180].ravel()
        ss = np.einsum("ij,ij->i",train,train)
        b = (train@r)/ss
        q = np.sqrt(.001*(r@r/ss-b**2))
        lo,hi = [slots(p[name][180:]+v[:,None,None]*z,5) for v in (b-q,b+q)]
        num = displaced(lo,hi,5)
        impact = abs(np.einsum("ijk,jk->ij",lo-hi,ytest))/5
        count = (num>1e-8).sum(1)
        summary = np.column_stack((b,q,count,num.mean(1),impact.mean(1),
                                   (impact.round(8)>=.1).sum(1)))
        same(ans.iloc[:,3:],summary)
        note(f"  {name}+beta*z. {sum(count[1:500]>=count[0])}/499 unrestricted and "
             f"{sum(count[500:]>=count[0])}/499 within-division relabelings "
             f"match or exceed {count[0]} switching months.")


def swaps(states, div, W):
    table = read("swaps")
    fits = read("fits")
    slopes = fits[(fits.series=="SA")&(fits.h==1)].set_index("year").b
    expected = {(states[i],states[j],states[k]) for i,j in zip(*np.where(W>0))
                for k in range(N) if k!=i and W[i,k]==0 and div[k]==div[j]}
    assert len(table)==20*len(expected)
    byyear = table.groupby("year")
    assert set(byyear.groups)==set(slopes.index)
    for year,df in byyear:
        assert set(zip(df.recipient,df.positive,df.negative))==expected
        pred = [.5*slopes.loc[year]/np.count_nonzero(W[states.index(s)]) for s in df.recipient]
        same(df.contrast,pred)
    note(f"Validated all {len(table):,} specified mathematical perturbations. "
         "The fitted contrasts have no causal interpretation.")


def main():
    note("Independent numerical audit of the frozen files")
    note("The program reads no external services and imports no original analysis scripts.")
    states,div,W = geography()
    swaps(states,div,W)
    for series in ("NSA","SA"):
        times,u = panel(series,states)
        for h in (1,3):
            target,X,tree,y = design(times,u,h,div,W)
            p,audits = replay(series,h,states,target,X,tree,y)
            checks(series,h,p,states)
            if series=="SA":
                rankings(h,p,states)
                graph_checks(h,X,y,audits,p,div,W)
    note("Interpretation limits")
    note("1. No training target is later than the earliest origin in its test year. "
         "That month is assumed observed. Revised histories allow a retrospective backtest only. "
         "Publication delays, seasonal adjustment revisions and vintage availability remain untested.")
    note("2. Baselines and the projection of the neighbor signal are re-estimated annually. "
         "Only the two calibrated slopes are held fixed over 2020-2024. "
         "The 0.1% tolerance constrains calibration MSE relative to its minimum, without "
         "guaranteeing a loss bound over the subsequent 60 months.")
    note("3. Full-sample loss profiles are descriptive. The 6-, 12- and 24-month circular "
         "bootstrap intervals condition on the forecast paths and do not account for model, "
         "horizon, tolerance, cutoff or list-size selection. A 12-month run can straddle years.")
    note("4. Thresholds describe continuous affine-score crossings. Endpoint ties use "
         "nine decimal places and fractional allocation. A switched list does not imply "
         "outcome improvement or identify an effect of geographic proximity.")
    note("PASS. All assertions above completed.")
    (OUT/"independent.txt").write_text("\n".join(LOG)+"\n",encoding="utf-8")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so that all assertions are enabled.")
    with threadpool_limits(1):
        main()

