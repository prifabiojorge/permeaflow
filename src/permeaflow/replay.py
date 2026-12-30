"""Retrospective reconstruction. No simulation, submission or state inference."""
import json
from pathlib import Path
import numpy as np
from . import __version__, gates
from .audit import AuditTrail
from .state import sha256_file
from .isd import integrate_isd, _trapz
from .wham import wham


def select(full, combined, discard=2000):
    t, a = full.T
    u, b = combined.T
    if not np.isfinite(full).all() or not np.isfinite(combined).all() or not np.array_equal(a,b):
        raise ValueError("Invalid or different paired positions")
    n = len(t)//2
    expected = np.arange(n)*2
    if (n < 2 or not np.array_equal(t,np.tile(expected,2)) or
            not np.array_equal(u,np.r_[expected,expected+expected[-1]])):
        raise ValueError("Expected two equal 2 ps segments with one reset and one duplicate")
    if discard >= expected[-1]:
        raise ValueError("Insufficient segment length")
    return a[t>=discard], b[u>=discard]


def integrate_acf(c, cap_ps=None):
    if cap_ps is not None and (cap_ps < 2 or cap_ps % 2):
        raise ValueError("Cap must be a positive multiple of 2 ps")
    negative = np.flatnonzero(c<0)
    stop = int(negative[0]) if negative.size else len(c)
    if cap_ps is not None:
        stop = min(stop, int(cap_ps//2)+1)
    tau = float(_trapz(c[:stop], dx=2.))
    if not np.isfinite(tau) or tau <= 0:
        raise ValueError("ACF has no positive integration interval")
    return tau


def paired_profiles(rows):
    means, values, lags = [], [[],[]], []
    for replica in rows:
        centers, pairs = [], [[],[]]
        for a in replica:
            x = a-a.mean()
            w = np.fft.rfft(x,2*len(x))
            c = np.fft.irfft(w*w.conj())[:len(x)]
            if c[0] <= 0:
                raise ValueError("Constant coordinate")
            c /= c[0]
            neg = np.flatnonzero(c<0)
            lags.append(int(neg[0])*2 if neg.size else None)
            centers.append(a.mean())
            for i, cap in enumerate([None,50]):
                pairs[i].append(1000*a.var()/integrate_acf(c,cap))
        order = np.argsort(centers)
        means.append(np.asarray(centers)[order])
        if np.any(np.diff(means[-1])<=0):
            raise ValueError("Duplicate window means")
        for i in range(2):
            values[i].append(np.asarray(pairs[i])[order])
    grid = np.linspace(np.min(means),np.max(means),100)
    profiles = []
    for replica_values in values:
        m = np.array([np.interp(grid,x,y) for x,y in zip(means,replica_values)])
        profiles.append(np.c_[grid,m.mean(0),m.std(0)])
    return profiles, lags


def fixture():
    rng = np.random.default_rng(938)
    for r in range(3):
        for w,z in enumerate(np.linspace(.04,4.51,9)):
            t = np.arange(501)*2
            y = np.empty(1002)
            y[0] = 0
            for i in range(1,len(y)):
                y[i] = .98*y[i-1]+rng.normal(0,.007)
            yield r,w,np.c_[np.tile(t,2),z+y],np.c_[np.r_[t,t+1000],z+y]


def run(args):
    if args.demo == bool(args.public) or (args.raw and args.demo):
        raise ValueError("Choose --demo or --public DATA [--raw CASE]")
    out = Path(args.run_dir)
    if out.exists() and any(out.iterdir()):
        raise ValueError("Use an empty run directory")
    trail = AuditTrail(out)
    sources = {}
    def read(p, csv=False):
        sources[str(p)] = sha256_file(p)
        return np.loadtxt(p, delimiter="," if csv else None,skiprows=int(csv),comments=["#","@"])
    report = dict(version=__version__,inputs=sources,convergence="not assessed",
                  headline_peff_allowed=False,mode="demo" if args.demo else "raw" if args.raw else "public")
    if args.demo:
        z = np.linspace(.06,4.45,200)
        F = 5*np.exp(-z*z)
        bounds = (.06,4.45)
    else:
        pmfs = [read(args.public/f"pmf/pmf_replica{i}_full.xvg") for i in range(1,4)]
        z = pmfs[0][:,0]
        if not all(np.array_equal(p[:,0],z) for p in pmfs):
            raise ValueError("Expected common PMF grid")
        F = np.mean([p[:,1]-p[z>=3.5,1].mean() for p in pmfs],axis=0)
        ref = args.public/"diffusion/diffusion_profile.dat"
        public = read(ref)
        bounds = (.0406,4.48875)
    def calc(d, energy=F):
        return integrate_isd(z,energy,d[:,0],d[:,1]*1e-5,interval_nm=bounds,convention="archive")
    if not args.demo:
        report["public"] = calc(public)
    if args.raw or args.demo:
        if args.raw:
            centers = read(args.raw/"centros.csv",True).reshape(3,46,3)
            if not (np.all(centers[:,:,0]==np.arange(1,4)[:,None]) and
                    np.all(centers[:,:,1]==np.arange(46))):
                raise ValueError("Incorrect center order")
        def files():
            for r in range(3):
                for j in range(46):
                    base = args.raw/"fontes"/f"replica{r+1}"
                    yield r,j,*(read(base/f"umbrella_prod_{j}_pullx_{v}.xvg") for v in ("full","combined"))
        rows, hist = [[] for _ in range(3)], [[] for _ in range(3)]
        discard = 100 if args.demo else 2000
        for r,j,a,b in fixture() if args.demo else files():
            x,y = select(a,b,discard)
            if args.raw and (len(x),len(y)) != (8002,9002):
                raise ValueError("Unexpected counts")
            rows[r].append(y)
            hist[r].append(x)
            trail.record("time","reset and duplicate","warn",dict(replica=r+1,window=j,
                         WHAM=len(x),diffusion=len(y),duplicate_ps=float(b[len(b)//2,0])))
        report.update(discard_ps=discard,step_ps=2,windows_per_replica=len(rows[0]),
                      warning="Reset in full. Joined series retains duplicate timestamp. All states retained.",
                      endpoint="Last sample before first negative or record end, optionally capped at 50 ps")
        (d,h),lags = paired_profiles(rows)
        report["first_negative_ps"] = lags
        if args.raw:
            # Historical np.interp held the endpoint constant over the rounding gap.
            # Preserve a strict common-support control before reproducing this convention.
            delta = float(d[0,0]-bounds[0])
            if abs(delta) > .000050001:
                raise ValueError("Endpoint differs beyond archive precision")
            strict = (max(bounds[0],d[0,0]),bounds[1])
            controls = [integrate_isd(z,F,v[:,0],v[:,1]*1e-5,interval_nm=strict,
                                      convention="archive")["peff_cm_s"] for v in (d,h)]
            report.update(common_start_nm=float(strict[0]),common_P=controls,
                          common_delta_pct=100*(controls[1]/controls[0]-1),
                          endpoint_hold_nm=max(0.,delta))
            trail.record("interval","explicit endpoint hold for rounded archive domain","warn",
                         {"hold_nm":max(0.,delta),"strict_control":controls})
        def historical(v):
            if v[0,0]>bounds[0]:
                v = np.vstack(([bounds[0],*v[0,1:]],v))
            return calc(v)
        report["uncapped"] = historical(d)
        report["cap50"] = historical(h)
        report["cap_only_pct"] = 100*(report["cap50"]["peff_cm_s"]/report["uncapped"]["peff_cm_s"]-1)
        for name,p in [("uncapped",d),("cap50",h)]:
            np.savetxt(out/(name+".csv"),p,delimiter=",",header="z_nm,D_1e-5_cm2_s,SD_1e-5_cm2_s")
        dest = out/"diffusion_profile.dat"
        dest.write_bytes(("# z(nm)  D_mean(10-5cm2/s)  D_std\n"+"".join(
            f"{x:.4f}  {y:.4f}  {s:.4f}\n" for x,y,s in d)).encode())
        if args.raw:
            recovered = np.loadtxt(dest)
            report.update(recovered_sha256=sha256_file(dest),reference_sha256=sha256_file(ref),
                          identical_bytes=dest.read_bytes()==ref.read_bytes(),
                          identical_lf=dest.read_bytes()==ref.read_bytes().replace(b"\r\n",b"\n"),
                          max_abs_error=np.max(abs(d-public),axis=0).tolist())
            if not np.allclose(d,public,rtol=0,atol=.000050001):
                raise ValueError("Reference mismatch beyond file precision")
            curves = []
            for r,samples in enumerate(hist):
                edges = np.arange(-.5,5.051,.05)
                gate = gates.p5_overlap(samples,edges)
                trail.record("wham","P5",gate.verdict,gate.to_dict())
                if not gate.ok:
                    raise ValueError(gate.message)
                q = wham(samples,centers[r,:,2],1000,temperature_k=310.15,bin_width_nm=.01)
                p = np.interp(z,q["z_nm"],q["pmf_kj_mol"])
                curves.append(p-p[z>=3.5].mean())
            local = np.mean(curves,0)
            report["reconstructed"] = calc(recovered,local)
            np.savetxt(out/"pmf.csv",np.column_stack([z,*curves,local,F]),delimiter=",",
                       header="z_nm,r1,r2,r3,raw,public")
    trail.record("replay","retrospective comparison","completed",{"mode":report["mode"]})
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf8")
    lines = ["# PermeaFlow "+__version__+" / "+report["mode"],
             "Retrospective calculation. Sampling convergence and physical accuracy unevaluated.",
             report.get("warning","Processed profiles only. No lag comparison from profiles alone.")]
    for k in ("public","uncapped","cap50","reconstructed"):
        if k in report:
            v=report[k]
            lines.append(f"{k} — P = {v['peff_cm_s']:.9g} cm/s, core = {100*v['core_fraction_z_le_0p5nm']:.4f}%")
    for k in ("cap_only_pct","endpoint_hold_nm","common_start_nm","common_P","common_delta_pct","identical_bytes","identical_lf","recovered_sha256"):
        if k in report:
            lines.append(f"{k} = {report[k]}")
    (out/"report.md").write_text("\n\n".join(lines)+"\n",encoding="utf8")
    trail.write_manifest(sorted(out.glob("*")))
    print("\n".join(lines))
    return 0
