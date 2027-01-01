"""Draw the one-month, seasonally adjusted results in Figures 2–4.

Run python -B plotsA.py after run.py. The original map polygons are the 48
state polygons in the PySAL us_income example (us48.shp and us48.dbf).
Coordinates are read as longitude and latitude in degrees. Display projection
is spherical Albers equal-area conic, central meridian 96 W, standard
parallels 29.5 and 45.5 N, latitude of origin 23 N. Projection is only for
display. Forecast neighbours are from states48.gal in run.py.
"""
from pathlib import Path
import json
import struct
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent / "paper" / "figures"
R = ROOT / "results"
WIDTH = 6.2
TEAL = "#146C72"
RUST = "#B94D2C"
INK = "#1A3444"
MID = "#567181"
GRID = "#D5DFE2"
mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8.5, "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5, "axes.linewidth": .65, "axes.edgecolor": MID,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42,
    "svg.fonttype": "none", "svg.hashsalt": "state-forecast-errors",
    "figure.facecolor": "white", "savefig.facecolor": "white", "figure.dpi": 144,
    "path.simplify": False, "lines.solid_capstyle": "round",
})


def save(fig, name):
    fig.canvas.draw()
    if len(fig.axes) > 1:
        bounds = np.array([a.get_position().bounds for a in fig.axes])
        assert np.allclose(np.ptp(bounds[:, 1:], axis=0), 0)
        assert np.allclose(np.ptp(np.diff(bounds[:, 0])), 0)
        # Optional independent audit when the Nature Figure utility is on PYTHONPATH.
        try:
            from audit_panel_alignment import require_matplotlib_panel_alignment
        except ImportError:
            pass
        else:
            check = require_matplotlib_panel_alignment(fig, strict=True)
            print(name, "panel alignment", json.dumps(check.get("layout", {})))
    print(name, "size in inches", fig.get_size_inches())
    fig.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None})
    fig.savefig(OUT / f"{name}.svg", metadata={"Date": None})
    fig.savefig(OUT / f"{name}.png", dpi=600)
    plt.close(fig)


def albers(points):
    lon, lat = np.deg2rad(np.asarray(points)).T
    phi1, phi2, phi0, lam0 = np.deg2rad([29.5, 45.5, 23, -96])
    n = (np.sin(phi1) + np.sin(phi2)) / 2
    c = np.cos(phi1) ** 2 + 2 * n * np.sin(phi1)
    rho = lambda phi: np.sqrt(c - 2 * n * np.sin(phi)) / n
    theta = n * (lon - lam0)
    return np.stack([rho(lat) * np.sin(theta), rho(phi0) - rho(lat) * np.cos(theta)], axis=-1)


def state_shapes():
    """Parse the bundled polygon shapefile and identify states by STATE_ABBR."""
    shp = (ROOT / "us48.shp").read_bytes()
    dbf = (ROOT / "us48.dbf").read_bytes()
    nstate, header, stride = struct.unpack_from("<IHH", dbf, 4)
    assert nstate == 48 and dbf[header - 33:header - 23] == b"STATE_ABBR"
    pos = 100
    polygons = {}
    for i in range(nstate):
        stop = header + stride * (i + 1)
        abbr = dbf[stop - 2:stop].decode("ascii")
        record_no, length = struct.unpack_from(">2i", shp, pos)
        assert record_no == i + 1 and struct.unpack_from("<i", shp, pos + 8)[0] == 5
        count, points = struct.unpack_from("<2i", shp, pos + 44)
        offsets = np.frombuffer(shp, "<i4", count, offset=pos + 52)
        xy = np.frombuffer(shp, "<f8", points * 2, offset=pos + 52 + 4 * count)
        polygons[abbr] = np.split(albers(xy.reshape(-1, 2)), offsets[1:])
        pos += length * 2 + 8
    assert pos == len(shp)
    return polygons


def state_map(state_error):
    # Label positions, in lon/lat, lie on the main landmass of each state.
    anchors = {
        "WA": (-120.5,47.4), "OR": (-120.6,43.9), "CA": (-120,37.2),
        "ID": (-114.4,43.8), "NV": (-116.7,39.3), "UT": (-111.7,39.3),
        "AZ": (-111.8,34.3), "MT": (-109.4,47), "WY": (-107.6,43),
        "CO": (-105.6,39), "NM": (-106.1,34.6), "ND": (-100.5,47.5),
        "SD": (-100.2,44.4), "NE": (-99.8,41.6), "KS": (-98.4,38.5),
        "OK": (-97,35.5), "TX": (-99.4,31.3), "MN": (-94.6,46.1),
        "IA": (-93.5,42.1), "MO": (-92.5,38.5), "AR": (-92.5,34.9),
        "LA": (-92.4,31.3), "WI": (-89.8,44.5), "IL": (-89.1,40.1),
        "MS": (-89.65,32.8), "MI": (-84.7,43.5), "IN": (-86.15,40),
        "KY": (-84.9,37.5), "TN": (-86.25,35.85), "AL": (-86.7,32.9),
        "GA": (-83.45,32.65), "FL": (-81.6,27.7), "SC": (-80.85,33.9),
        "NC": (-79.1,35.55), "VA": (-78.3,37.45), "WV": (-80.65,38.7),
        "OH": (-82.75,40.35), "PA": (-77.9,40.9), "NY": (-75.5,42.9),
        "ME": (-69.15,45.55), "VT": (-72.72,44.1), "NH": (-71.48,43.52),
        "MA": (-71.6,42.3), "RI": (-71.53,41.64), "CT": (-72.7,41.56),
        "NJ": (-74.57,40.03), "DE": (-75.47,38.88), "MD": (-76.85,39.26)
    }
    external = {
        "VT": (352,239), "NH": (428,217), "MA": (428,200), "RI": (428,183),
        "CT": (428,166), "NJ": (428,149), "DE": (428,132), "MD": (428,115)
    }
    shapes = state_shapes()
    assert set(anchors) == set(shapes) == set(state_error.index)
    xy = np.vstack([poly for parts in shapes.values() for poly in parts])
    scale = 405 / np.ptp(xy[:, 0])
    def page(z):
        return (z - xy.min(axis=0)) * scale + [6, 10]
    height = 3.8
    fig = plt.figure(figsize=(WIDTH, height))
    ax = fig.add_axes([0,0,1,1])
    ax.set(xlim=(0, WIDTH * 72), ylim=(0, height * 72))
    ax.set_axis_off()
    color = mpl.colors.LinearSegmentedColormap.from_list("gain", [TEAL, "#F6F6F1", RUST], N=512)
    norm = mpl.colors.Normalize(-.009, .009)
    assert state_error.abs().max() < .009
    for st, parts in shapes.items():
        rgb = color(norm(state_error[st]))
        for p in parts:
            ax.add_patch(Polygon(page(p), closed=True, facecolor=rgb, edgecolor="#617A82",
                                 lw=.33, joinstyle="round", zorder=1))
        a = page(albers(anchors[st]))
        assert any(mpl.path.Path(page(part)).contains_point(a) for part in parts), st
        if st in external:
            b = external[st]
            end = (b[0] + (9 if st == "VT" else -9), b[1])
            ax.plot([a[0], end[0]], [a[1], end[1]], lw=.65, color=INK, zorder=3)
            ax.plot(*a, "o", ms=2.3, mfc=INK, mec="white", mew=.45, zorder=4)
            a, fg = b, INK
        else:
            fg = "white" if abs(state_error[st]) > .006 else INK
        ax.text(*a, st, ha="center", va="center", fontsize=8, weight="bold", color=fg, zorder=5)
    # The key occupies the ocean west of the Baja California peninsula.
    x, y, w = 19, 39, 114
    ax.text(x + w / 2, y + 18, "RMSE difference, G − D (pp)", ha="center", va="center", fontsize=8.2, weight="bold")
    for i in range(160):
        ax.add_patch(Rectangle((x + i*w/160, y), w/160+.6, 8, facecolor=color((i+.5)/160),
                               edgecolor="none", linewidth=0))
    for dx, txt in ((0,"−0.009"), (w/2,"0"), (w,"+0.009")):
        ax.text(x + dx, y - 8, txt, ha="center", va="center", fontsize=8)
    neg = int((state_error < 0).sum())
    pos = int((state_error > 0).sum())
    ax.text(x - 8, y - 23, f"{neg} favor G", color=TEAL, weight="bold", fontsize=8.5, va="center")
    ax.text(x + w + 8, y - 23, f"{pos} favor D", color=RUST, weight="bold", fontsize=8.5, va="center", ha="right")
    save(fig, "map")


def performance(errors):
    periods = [
        ("early", "2005–2019", (.117, .165), [.12, .13, .14, .15, .16]),
        ("shock", "2020–2021", (2.07, 3.78), [2.2,2.6,3.0,3.4]),
        ("late", "2022–2024", (.059, .094), [.06,.07,.08,.09])
    ]
    models = ["P","L","D","G","B","BG"]
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 3.1), sharey=True)
    fig.subplots_adjust(left=.09, right=.97, top=.88, bottom=.325, wspace=.22)
    for i, (ax, (period, title, lim, ticks)) in enumerate(zip(axes, periods)):
        v = errors[errors.period == period].set_index("model").RMSE
        ax.set_xticks(ticks)
        ax.set_xlim(lim)
        ax.set_ylim(-.55, 5.55)
        ax.set_yticks(np.arange(5,-1,-1), models)
        ax.tick_params(axis="y", length=0, pad=6)
        ax.tick_params(axis="x", length=2.5, pad=4)
        ax.grid(axis="x", c=GRID, lw=.55)
        for y in np.arange(6):
            ax.axhline(y, lw=.5, c="#E0E7E9", zorder=0)
        for k, y in zip(models, range(5,-1,-1)):
            col = TEAL if k in ("G","BG") else INK
            marker = "s" if k in ("B","BG") else "o"
            fill = "white" if k in ("D","B") else col
            ax.plot(v[k], y, marker=marker, mfc=fill, mec=col, ms=6, mew=1.1, zorder=3)
        ax.set_title(title, fontsize=10, weight="bold", pad=8)
        ax.text(-.03, 1.13, "abc"[i], transform=ax.transAxes, va="center", ha="left", fontsize=10, weight="bold")
        for j,(new,base) in enumerate([("G","D"),("BG","B")]):
            dv = v[new]-v[base]
            print(title,new,base,dv)
            y = -.355-j*.118
            ax.text(.5, y, f"{dv:+.5f}".replace("-", "−"), transform=ax.transAxes, va="center", ha="center", fontsize=9, color=INK)
            if not i:
                ax.text(-.02, y, f"{new} − {base}", transform=ax.transAxes, ha="right", va="center", weight="bold", fontsize=8.5)
    fig.text(.52, .188, "RMSE (percentage points)     ·     Lower is better", ha="center", va="center", fontsize=9)
    save(fig, "performance")


def placebos(errors):
    # The ECDF avoids bin or bandwidth choices. Observed positions and strict
    # lower-tail counts coincide because no placebo ties the observed value.
    data = pd.read_csv(R / "placebos.csv").query("h == 1")
    obs = errors.query("period == 'all' and model == 'G'").iloc[0]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.15), sharey=True)
    fig.subplots_adjust(left=.119, right=.973, top=.78, bottom=.24, wspace=.19)
    for i,(ax,metric,lim,ticks) in enumerate(zip(axes, ["RMSE","MAE"],
            [(1.1463,1.15032),(.190095,.19066)],
            [[1.1465,1.1475,1.1485,1.1495],[.1901,.19025,.1904,.19055]])):
        actual = obs[metric]
        ax.set_yticks([0,25,50,75,100])
        ax.set_ylim(-2,102)
        ax.set_xticks(ticks)
        ax.set_xlim(lim)
        ax.ticklabel_format(axis="x", style="plain", useOffset=False)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", length=3, pad=4)
        ax.grid(axis="y", c=GRID, lw=.55)
        ax.set_xlabel(f"{metric} (percentage points)", fontsize=9, weight="bold", labelpad=6)
        ax.text(-.035, 1.10, "ab"[i], transform=ax.transAxes, va="center", ha="left", fontsize=10, weight="bold")
        ax.axvline(actual, lw=1.2, c=RUST, zorder=1)
        ax.text(actual, 112, f"G = {actual:.6f}", color=RUST, weight="bold", ha="center", va="center", fontsize=8.5)
        for j, (k,col,ls) in enumerate([("free",TEAL,"-"),("within",INK,(0,(3,2)))]):
            vals = np.sort(data.loc[data.kind==k,metric.lower()].to_numpy())
            assert len(vals) == 499 and not np.any(vals == actual)
            n = int(sum(vals < actual))
            y = n / len(vals) * 100
            print(metric, k, n, len(vals), y)
            ax.step(np.r_[lim[0],vals,lim[1]], np.r_[0,np.arange(1,500)/499*100,100],
                    where="post", lw=1.35, color=col, ls=ls)
            ax.plot(actual, y, "o", ms=4.2, mfc=col, mec="white", mew=.6, zorder=6)
            tx = .20 if i==0 else .81
            ty = (.885, .66)[j] if i==0 else (.11,.33)[j]
            name = ("Global","Within")[j]
            ax.text(tx,ty,f"{name}  {n}/499",transform=ax.transAxes,color=col,ha="center",va="center",fontsize=8.5,weight="bold")
    axes[0].set_ylabel("Cumulative share of maps (%)", fontsize=9, labelpad=3)
    keys = [Line2D([],[],color=TEAL,lw=1.6,label="Global relabeling"),
            Line2D([],[],color=INK,lw=1.6,ls=(0,(3,2)),label="Within division"),
            Line2D([],[],color=RUST,lw=1.4,label="Observed map (G)")]
    fig.legend(handles=keys, loc="upper center", bbox_to_anchor=(.53,1.012), ncol=3, fontsize=8.5, handlelength=2, columnspacing=1.7)
    fig.text(.54,.045,"Lower error is better",va="center",ha="center",fontsize=8.5)
    save(fig,"placebos")


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    e = pd.read_csv(R / "errors.csv").query("series == 'SA' and h == 1")
    state_error = pd.read_csv(R / "states.csv").query("h == 1").set_index("state").drmse
    # Validate all plotted point scores against the stored forecast panel.
    df = pd.read_csv(R / "SA1.csv", parse_dates=["date"])
    assert df.shape[0] == 240*48 and df.groupby("state").size().eq(240).all()
    assert df.drop_duplicates(["date","state"]).shape == df.shape
    state = np.sqrt(df[["G","D"]].sub(df.target,axis="index").pow(2).groupby(df.state).mean())
    assert np.allclose((state.G-state.D).loc[state_error.index], state_error, atol=1e-10)
    y = df.date.dt.year
    for k, m in (("early", y<2020), ("shock", y.between(2020,2021)), ("late",y>=2022), ("all",y>0)):
        nums = e[e.period == k].set_index("model")
        losses = df.loc[m,nums.index].sub(df.loc[m,"target"],axis="index")
        assert np.allclose(np.sqrt(losses.pow(2).mean()),nums.RMSE,atol=1e-10)
        assert np.allclose(losses.abs().mean(),nums.MAE,atol=1e-10)
    state_map(state_error)
    performance(e)
    placebos(e)


if __name__ == "__main__":
    main()
