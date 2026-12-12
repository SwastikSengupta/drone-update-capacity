"""Independent checks of the revision. Python, NumPy. Run after reanalyze.py."""
import csv, json, math
import numpy as np
from reanalyze import OUT,K,ell,b,dt,dx,v,a,s,root,area_term,types,rates,local_slope
def csvread(name):
    return list(csv.DictReader((OUT/name).open(encoding="utf8")))
summary=json.loads((OUT/'summary.json').read_text())
def numerical(T,typ,base=b,scale=1,delay=ell):
    # Split at the speed crossover. Integrate directly rather than using the antiderivatives.
    x,w=np.polynomial.legendre.leggauss(12)
    end=delay+T
    cuts=sorted(set([delay,min(dx,end),end]))
    val=0.
    for l,h in zip(cuts,cuts[1:]):
        z=l+(h-l)*(x+1)/2
        r=v*z if typ=='position' else np.where(z<=2*v/a,a*z*z/2,v*z)
        val+=(h-l)/2*np.dot(w,(base+scale*r)**2)
    return val/T
def age_replay(n,u,typ):
    # Chronological batch generation and queue delivery, in contrast to the
    # direct inverse report index used in reanalyze.py.
    cap=0.
    ptr=0
    stamps=np.zeros(n)
    batches=[]
    pairs=np.zeros(3,dtype=np.int64)
    ties_corrected=np.zeros(3,dtype=np.int64)
    for k in range(1800):
        t=k*dt
        cap+=u*dt
        sent=int(cap+1e-12)
        cap-=sent
        idx=(ptr+np.arange(sent))%n
        ptr=(ptr+sent)%n
        batches.append((t,idx))
        while batches and batches[0][0]+ell<=t+1.e-12:
            when,who=batches.pop(0)
            stamps[who]=when
        if k>=300:
            cnt=int(np.sum(t-stamps<=dx)) if typ=='intent' else 0
            exact=int(np.sum(t-stamps<=dx+1e-9)) if typ=='intent' else 0
            for total,j in [(pairs,cnt),(ties_corrected,exact)]:
                total += [math.comb(j,2),j*(n-j),math.comb(n-j,2)]
    return pairs,ties_corrected
def run():
    maxerr=maxder=0.
    for x in csvread("curves.csv"):
        mu=float(x['mu'])
        typ=x['report']
        for col,base,scale in [('screen',b,1),('fit',summary['alpha'],summary[typ]['k'])]:
            n=float(x[col])
            maxerr=max(maxerr,abs(n*numerical(n/mu,typ,base,scale)/K-1))
            derivative=math.log(root(mu*math.exp(1e-5),typ,base,scale)/root(mu*math.exp(-1e-5),typ,base,scale))/2e-5
            maxder=max(maxder,abs(derivative-local_slope(n,mu,typ,base,scale)))
        # Verify the main crossing using the independently stored seed means.
        points=s['curves'][f'{typ}|{mu}']['points']
        vals=np.array([[pt['N'],np.mean([r['los_per_ac_hour'] for r in pt['runs']])] for pt in points])
        j=np.flatnonzero(vals[:,1]>=.5)[0]
        assert np.all(vals[:j,1]<.5) and np.all(vals[j:,1]>.5)
        assert abs(float(x['crossing'])-np.interp(.5,vals[j-1:j+1,1],vals[j-1:j+1,0]))<1e-9
    for x in csvread('planning.csv'):
        for col,base,scale in [('screen_mu',b,1),('fit_mu',summary['alpha'],summary[x['report']]['k'])]:
            n=float(x['N'])
            maxerr=max(maxerr,abs(n*numerical(n/float(x[col]),x['report'],base,scale)/K-1))
    for row in summary['branch_check']['rows']:
        maxerr=max(maxerr,abs(row['N']*numerical(row['T'],'intent',2,1,0)/K-1))
    assert maxerr<1e-10 and maxder<1e-7
    maxdelta=0.
    for r in csvread('regimes.csv'):
        pairs,exact=age_replay(int(r['N']),float(r['mu']),r['report'])
        assert list(pairs)==[int(r[t+'_count']) for t in ('AA','AS','SS')]
        maxdelta=max(maxdelta,100*np.max(np.abs(pairs-exact))/sum(pairs))
    for j in (1,2,3,4,6):
        x,w=np.polynomial.legendre.leggauss(20)
        assert abs(np.dot(w,((x+1)/2)**j)/2-1/(j+1))<1e-12
        # log mu = ((1+j) log N + j log(1+eps N) + constant) / j
        f=lambda l: ((1+j)*l+j*math.log1p(.05*math.exp(l)))/j
        assert abs(2e-5/(f(1e-5)-f(-1e-5))-j/(1+j+j*.05/1.05))<1e-9
    # Constant-clock and age-zero limiting upper bounds.
    assert abs(summary['position']['fixed_delay_limit']-K/(b+v*ell)**2)<1e-4
    assert abs(summary['intent']['fixed_delay_limit']-K/(b+a*ell**2/2)**2)<1e-4
    checks=dict(relative_area_residual=float(maxerr),slope_error=float(maxder),tie_change_percentage_points=float(maxdelta),crossings=16,chronological_replays=16,grid_rows=len(csvread('all_grid.csv')),planning_rows=6,checks='passed')
    (OUT/'crosschecks.json').write_text(json.dumps(checks,indent=2))
    print(checks)
if __name__=='__main__':run()
