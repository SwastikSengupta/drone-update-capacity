"""Independent revision analysis. Python 3.12, NumPy only.
Run from any directory. Reads only the supplied seed-level records and old
point estimates for cross-checks. No new trajectories are generated here.
"""
from pathlib import Path
from itertools import combinations_with_replacement
import csv, json, math, hashlib
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results'
OUT.mkdir(exist_ok=True)
read=lambda p: json.loads((ROOT/p).read_text(encoding='utf8'))
s=read('data/sweep.json')
fine=read('data/timestep_capacity.json')
old=read('original/analysis.json')
P=s['params']
V=P['A']
K=V/math.pi
v=P['v']
a=P['a']
ell=P['ell']
b=P['s0_eff']/2
dt=P['dt']
dx=2*v/a
types=('position','intent')
rates=np.array(sorted(c['mu'] for c in s['curves'].values() if c['twin']=='position'))
train=[0,2,4,6]
test=[1,3,5,7]
seeds=P['seed_values']
def savecsv(path,rows):
    with (OUT/path).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def check_episodes():
    blocks=[[r for c in s['curves'].values() for p in c['points'] for r in p['runs']],
        [r for p in s['control_perfect_twin']['points'] for r in p['runs']],
        s['age_queue_validation'],[r for row in s['timestep_validation'] for key in ['dt=0.1','dt=0.2'] for r in row[key]['runs']],
        [r for row in fine['cases'] for grp in row['runs_dt_01'] for r in grp]]
    assert list(map(len,blocks))==[896,56,6,24,84]
    for i,group in enumerate(blocks):
        for r in group:
            assert r['delivered_updates']+r['pending_updates']==r['scheduled_updates']
            hours=r['N']*(180 if i==3 else 300)/3600
            assert abs(r['los_events']/hours-r['los_per_ac_hour'])<1e-9
    return dict(episodes=sum(map(len,blocks)),partition=list(map(len,blocks)),max_fleet=[max(r['N'] for r in group) for group in blocks],sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted((ROOT/'data').glob('*.json'))})
def replay(p,mu,typ):
    """At control time k*dt the last delivered batch was sent at (k-1)*dt.
    The nth report, numbered from one, was generated at (ceil(n/(mu*dt))-1)*dt.
    We use the actual floating clock and <= comparison of the archived simulator.
    """
    N=p['N']
    assert 0<ell<dt and (mu*dt*4).is_integer()
    steps=np.arange(round(P['T_warm']/dt),round((P['T_warm']+P['T_sim'])/dt))
    total=np.floor(steps*dt*mu+1e-10).astype('int64')[:,None]
    last=total-np.arange(N)[None,:]
    assert last.min()>0
    times=steps[:,None]*dt
    stamps=(np.ceil(last/(dt*mu))-1)*dt
    ages=times-stamps
    fast=(ages<=dx).sum(axis=1) if typ=='intent' else np.zeros(len(steps),dtype=int)
    slow=N-fast
    for r in p['runs']:
        assert abs(ages.mean()-r['age_mean'])<1e-8
        assert abs((ages**2).mean()-r['age_second_moment'])<1e-7
        assert abs(ages.max()-r['age_peak'])<1e-8
        assert abs(fast.mean()/N-r['intent_extrapolated_fraction'])<1e-9
    counts=np.array([(fast*(fast-1)//2).sum(),(fast*slow).sum(),(slow*(slow-1)//2).sum()])
    denom=len(steps)*N*(N-1)//2
    assert counts.sum()==denom
    rr=v*ages if typ=='position' else np.minimum(v*ages,a*ages**2/2)
    X=(ages-ell)/(N/mu)
    return dict(report=typ,mu=float(mu),N=N,mean_age_s=p['runs'][0]['age_mean'],peak_s=float(ages.max()),mean_radius_m=float(rr.mean()),R=float(rr.mean()/b),budget='age' if rr.mean()>=b else 'fixed',AA=float(counts[0]/denom),AS=float(counts[1]/denom),SS=float(counts[2]/denom),pair_ticks=denom,AA_count=int(counts[0]),AS_count=int(counts[1]),SS_count=int(counts[2]),mean_X=float(X.mean()),m2=float((X**2).mean()),m4=float((X**4).mean()),clock_ties=int((np.abs(ages-dx)<1e-9).sum()),ties_above=int(((np.abs(ages-dx)<1e-9)&(ages>dx)).sum()))
def moments(T,typ,delay=ell):
    """First two moments of r(D) for a uniform continuous age window."""
    z=np.asarray(T,dtype=float)+delay
    def moment(j):
        if typ=='position': return v**j*(z**(j+1)-delay**(j+1))/(j+1)/T
        cut=np.minimum(z,dx)
        assert delay<dx
        return ((a/2)**j*(cut**(2*j+1)-delay**(2*j+1))/(2*j+1)+v**j*(z**(j+1)-cut**(j+1))/(j+1))/T
    return moment(1),moment(2)
def area_term(T,typ,base=b,kappa=1.,delay=ell):
    m1,m2=moments(T,typ,delay)
    return base**2+2*base*kappa*m1+kappa**2*m2
def root(mu,typ,base=b,kappa=1.0,delay=ell):
    low,high=0.,K/base**2
    for _ in range(62):
        n=(low+high)/2
        if n*area_term(n/mu,typ,base,kappa,delay)>K: high=n
        else:low=n
    return float((low+high)/2)
def invert(n,typ,base=b,kappa=1.,delay=ell):
    lo,hi=0.,100000.
    assert root(hi,typ,base,kappa,delay)>n
    for _ in range(65):
        mid=(lo+hi)/2
        if root(mid,typ,base,kappa,delay)>n:hi=mid
        else:lo=mid
    return (lo+hi)/2
def local_slope(n,mu,typ,base,kappa):
    t=n/mu
    z=ell+t
    radius=v*z if typ=='position' else min(v*z,a*z*z/2)
    return 1-area_term(t,typ,base,kappa)/(base+kappa*radius)**2
def pava(y):
    pools=[]
    for x in y:
        pools.append((x,1))
        while len(pools)>1 and pools[-2][0]/pools[-2][1]>pools[-1][0]/pools[-1][1]:
            r,m=pools.pop()
            l,n=pools.pop()
            pools.append((l+r,n+m))
    return np.array([v/n for v,n in pools for _ in range(n)])
def crossing(ns,y,target=.5):
    yy=pava(y)
    if yy[0]>target or yy[-1]<target: return np.nan
    j=np.searchsorted(yy,target)
    if yy[j]==target: return float(ns[j])
    return float(ns[j-1]+(ns[j]-ns[j-1])*(target-yy[j-1])/(yy[j]-yy[j-1]))
# Enumerate the exact seven-block bootstrap instead of sampling the same
# assignments repeatedly. All curves share a draw, including perfect state.
counts=np.array([np.bincount(c,minlength=7) for c in combinations_with_replacement(range(7),7)])
weights=np.array([math.factorial(7)//math.prod(math.factorial(int(x)) for x in c) for c in counts])
assert len(counts)==1716 and sum(weights)==7**7
center=np.flatnonzero(np.all(counts==1,axis=1))[0]
def interval(y):
    assert np.isfinite(y).all()
    order=np.argsort(y)
    cdf=np.cumsum(weights[order])/sum(weights)
    return np.asarray(y)[order][np.searchsorted(cdf,[.025,.975])].tolist()
def curves(ns,groups):
    assert all([r['seed'] for r in g]==seeds for g in groups)
    z=np.array([[r['los_events']*12/r['N'] for r in g] for g in groups])
    assert all(all(r['N']==n for r in g) for n,g in zip(ns,groups))
    return np.array([crossing(ns,y) for y in counts@z.T/7])
def bootstrap(points):
    return curves([pt['N'] for pt in points],[pt['runs'] for pt in points])
def slopes(y):
    x=np.log(rates)
    return np.log(y)@(x-x.mean())/np.sum((x-x.mean())**2)
def refit(obs,typ,base):
    t=obs[:,train]/rates[train]
    f,g=moments(t,typ)
    def loss(h):
        return np.sum(np.log(obs[:,train]*(base[:,None]**2+2*base[:,None]*h[:,None]*f+h[:,None]**2*g)/K)**2,axis=1)
    l=np.full(len(obs),.05)
    r=np.full(len(obs),8.)
    for _ in range(68):
        a1=(2*l+r)/3
        a2=(l+2*r)/3
        left=loss(a1)<loss(a2)
        l,r=np.where(left,l,a1),np.where(left,a2,r)
    return (l+r)/2
def example():
    # Deliberately small positive allowance with exact mixed polynomial.
    rows=[]
    for t in (7.,4.):
        n=float(K/area_term(t,'intent',2.,1.,0.))
        rows.append(dict(T=t,N=n,mu=n/t))
    return dict(rows=rows,secant=math.log(rows[1]['N']/rows[0]['N'])/math.log(rows[1]['mu']/rows[0]['mu']))
def run():
    report=check_episodes()
    ideal=bootstrap(s['control_perfect_twin']['points'])
    alphas=np.sqrt(K/ideal)
    alpha=float(alphas[center])
    report.update(perfect=float(ideal[center]),perfect_interval=interval(ideal),alpha=alpha,alpha_interval=interval(alphas),perfect_screen=K/b**2,ratio=float(ideal[center]*b**2/K),branch_check=example(),unique_counts=len(counts),ordered_bootstrap=int(weights.sum()))
    assert abs(report['perfect']-old['perfect_twin_control']['N_operational'])<1e-7
    grid=[]
    selected=[]
    output=[]
    examples=[]
    for typ in types:
        cs=[s['curves'][f'{typ}|{mu}'] for mu in rates]
        obs=np.array([bootstrap(c['points']) for c in cs]).T
        kap=refit(obs,typ,alphas)
        k=float(kap[center])
        assert abs(k-old['heldout_calibration'][typ]['kappa'])<1e-6
        predicted=np.array([root(u,typ,alpha,k) for u in rates])
        screens=np.array([root(u,typ) for u in rates])
        observed=obs[center]
        err=100*(predicted[test]/observed[test]-1)
        # A two-parameter power law trained on the identical four rates.
        fit=np.polyfit(np.log(rates[train]),np.log(observed[train]),1)
        pred_power=np.exp(np.polyval(fit,np.log(rates)))
        power_err=100*(pred_power[test]/observed[test]-1)
        report[typ]=dict(k=k,k_interval=interval(kap),slope=float(slopes(observed)),slope_interval=interval(slopes(obs)),mixed_fit_slope=float(slopes(predicted)),screen_slope=float(slopes(screens)),mape=float(abs(err).mean()),errors_pct=err.tolist(),power_params=fit.tolist(),power_errors_pct=power_err.tolist(),power_mape=float(abs(power_err).mean()),fixed_delay_limit=root(1e10,typ))
        sensitivity={}
        for target in [.1,2.]:
            ys=[]
            for ix,c in enumerate(cs):
                points=c['points']
                means=[np.mean([r['los_per_ac_hour'] for r in pt['runs']]) for pt in points]
                est=crossing([pt['N'] for pt in points],means,target)
                assert abs(est-old['capacity'][typ][ix][f'N_sim@{target}'])<1e-7
                ys.append(est)
            sensitivity[str(target)]=dict(crossings=ys,slope=float(slopes(np.array(ys))))
        report[typ]['target_sensitivity']=sensitivity
        for i,c in enumerate(cs):
            n=observed[i]
            mu=rates[i]
            assert abs(n-old['capacity'][typ][i]['N_sim'])<1e-7 and abs(screens[i]-c['N_envelope'])<1e-5
            closest=min(c['points'],key=lambda pt:abs(pt['N']-n))
            for p in c['points']:
                row=replay(p,mu,typ)
                row['nearest']=p is closest
                grid.append(row)
                if row['nearest']:selected.append(row)
            low,high=interval(obs[:,i])
            m1,m2=moments(n/mu,typ)
            keff=(-alpha*m1+math.sqrt((alpha*m1)**2+m2*(K/n-alpha**2)))/m2
            output.append(dict(report=typ,mu=float(mu),role='test' if i in test else 'tune',crossing=n,lo=low,hi=high,screen=screens[i],fit=predicted[i],power=pred_power[i],fit_slope=local_slope(predicted[i],mu,typ,alpha,k),implied_k=keff,nearest_N=closest['N'],screen_R=float(moments(screens[i]/mu,typ)[0]/b)))
        for n in [100,200,500]:
            u=invert(n,typ)
            ufit=invert(n,typ,alpha,k)
            examples.append(dict(report=typ,N=n,screen_mu=u,screen_per_drone=u/n,fit_mu=ufit,fit_per_drone=ufit/n))
    checks=[]
    for row in fine['cases']:
        c=s['curves'][f"{row['twin']}|{row['mu']}"]
        coarse=bootstrap([p for p in c['points'] if p['N'] in row['N_values']])
        finer=curves(row['N_values'],row['runs_dt_01'])
        shift=100*(finer/coarse-1)
        assert abs(shift[center]-row['capacity_shift_pct'])<1e-6
        checks.append(dict(report=row['twin'],mu=row['mu'],coarse=coarse[center],fine=finer[center],change_pct=shift[center],change95=interval(shift)))
    report['dt']=checks
    report['agecheck']=max(abs(r['age_mean']-r['age_pred_mean']) for r in s['age_queue_validation'])
    report['m2range']=[min(r['m2'] for r in selected if r['report']=='position'),max(r['m2'] for r in selected if r['report']=='position')]
    report['m4range']=[min(r['m4'] for r in selected if r['report']=='intent'),max(r['m4'] for r in selected if r['report']=='intent')]
    report['drift']=[]
    for j in [2,4]:
        t=.05
        h=j*t/(1+t)
        report['drift'].append(dict(j=j,base=j/(1+j),perturbed=j/(1+j+h),first_order=j/(1+j)-j*h/(1+j)**2))
    savecsv('all_grid.csv',grid)
    savecsv('regimes.csv',selected)
    savecsv('curves.csv',output)
    savecsv('planning.csv',examples)
    (OUT/'summary.json').write_text(json.dumps(report,allow_nan=False,indent=2),encoding='utf8')
    print(json.dumps(report,indent=2))
if __name__=='__main__':run()
