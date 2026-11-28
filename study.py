from pathlib import Path
import numpy as np
import pandas as pd
import json,itertools,math,time,sys,hashlib
import lp_core
from lp_core import solve_lp,solve_adjust
W=Path(__file__).parent

def dataset(site):
    df=pd.read_csv(W/f'{site}.csv.gz',sep=';')
    df.timestamp=pd.to_datetime(df.timestamp,utc=True)
    meta=pd.read_csv(W/'metadata.csv').set_index('site_id').loc[site]
    blocks=[];periods=[]
    for pid,g in df.groupby('period_id', sort=True):
        if pid==0:continue
        g=g.sort_values('timestamp').reset_index(drop=True)
        assert len(g)==672 and (g.timestamp.diff().dropna()==pd.Timedelta(minutes=15)).all()
        assert np.isfinite(g.iloc[:,3:].to_numpy(float)).all()
        L=np.maximum(g.actual_consumption.to_numpy(float),0)
        G=np.maximum(g.actual_pv.to_numpy(float),0)
        pf=np.maximum(g[[f'pv_{j:02d}' for j in range(96)]].to_numpy(float),0)
        lf=np.maximum(g[[f'load_{j:02d}' for j in range(96)]].to_numpy(float),0)
        periods.append(int(pid))
        for start in [96,192,288,384,480]:
            fs={}
            for h in [0,6,12,18]:
                at=start+4*h
                fs[h]={'published':pf[at,:96-4*h],
                       'persistence':G[at-95:at+1][:96-4*h]}
            blocks.append(dict(pid=int(pid),date=str(g.timestamp.iloc[start]),
                L=L[start+1:start+97],G=G[start+1:start+97],lf=lf[start],fs=fs))
    desc=dict(site=int(site),days=len(blocks),periods=len(periods),
        first=blocks[0]['date'],last=blocks[-1]['date'],capacity=float(meta.capacity),
        power=float(meta.power),eta=float(meta.charge_efficiency),
        load_kWh=float(sum(b['L'].sum() for b in blocks)),
        pv_kWh=float(sum(b['G'].sum() for b in blocks)))
    desc['pv_load_ratio']=desc['pv_kWh']/desc['load_kWh']
    desc['load_cv']=float(np.std(np.concatenate([b['L'] for b in blocks]))/np.mean(np.concatenate([b['L'] for b in blocks])))
    return blocks,desc

def tariff(scale=1):
    p=np.full(96,.2);p[:28]=.1;p[68:84]=.3
    return p.mean()+scale*(p-p.mean())

def run(blocks,meta,x,y,z,prices=None,alpha=.5,beta=1.5,gate=True,
        plan_eps=0.,adjust_eps=1e-6,adjust_source=None,trace=False,legacy=False,lex_tol=1e-8,update_hours=None):
    lp_core.USE_LEX=not legacy;lp_core.LEX_TOL=lex_tol
    prices=tariff() if prices is None else np.asarray(prices)
    cap=meta['capacity'];e0=.5*cap;emin=.1*cap;emax=.9*cap;eta=meta['eta'];flow=meta['power']*.25
    source='published' if x else 'persistence';adjust_source=adjust_source or source
    reset=not bool(y);hours=[0,6,12,18] if z else [0]
    if update_hours is not None:hours=[0]+sorted(update_hours)
    e=e0;prev=None;rows=[];traces=[];checks=dict(soc=0.,bus=0.,bounds=0.,same_forecast_delta=0.,state_innovation=0.,overlap=0.)
    calls=0;skips=0;seen=0
    for b in blocks:
        if reset or b['pid']!=prev:e=e0
        prev=b['pid'];term=e0 if reset else None;start=e
        bp,cc,dd,ee,_=solve_lp(prices,b['lf'],b['fs'][0][source],e,eT=term,
             eta=eta,emin=emin,emax=emax,cmax=flow,plan_eps=plan_eps)
        ba=np.zeros(96);c=np.zeros(96);ds=np.zeros(96);en=np.zeros(96);gf_exec=np.zeros(96)
        last=None
        day_calls=0;day_skips=0
        for k,h in enumerate(hours):
            at=4*h;stop=4*hours[k+1] if k+1<len(hours) else 96
            gf=b['fs'][h][source if h==0 else adjust_source]
            if h==0:bb,cs,dds,es=bp,cc,dd,ee
            else:
                seen+=1
                la,lg,lb,lc,ld,le=last;off=at-la
                # Realized load/PV do not update battery SOC in this implementation.
                expected=float(le[off-1]);checks['state_innovation']=max(checks['state_innovation'],abs(e-expected))
                assert abs(e-expected)<1e-7, 'Carried state differs from cached trajectory'
                same=np.allclose(gf,lg[off:],atol=1e-10,rtol=0)
                if gate and same:
                    bb,cs,dds,es=lb[off:],lc[off:],ld[off:],le[off:]
                    skips+=1;day_skips+=1
                else:
                    bb,cs,dds,es,_=solve_adjust(prices[at:],b['lf'][at:],gf,bp[at:],e,eT=term,
                        eta=eta,emin=emin,emax=emax,cmax=flow,ba_floor=False,
                        eps=adjust_eps,alpha=alpha,beta=beta)
                    calls+=1;day_calls+=1
            n=stop-at;ba[at:stop]=bb[:n];c[at:stop]=cs[:n];ds[at:stop]=dds[:n];en[at:stop]=es[:n];gf_exec[at:stop]=gf[:n]
            e=float(es[n-1]);last=(at,gf,bb,cs,dds,es)
        u=np.maximum(b['L']+c-b['G']-ds-ba,0);u[u<1e-7]=0
        curt=b['G']+ds+ba+u-b['L']-c
        up=np.maximum(ba-bp,0);down=np.maximum(bp-ba,0)
        er=en-np.r_[start,en[:-1]]-eta*c+ds/eta
        checks['soc']=max(checks['soc'],float(abs(er).max()));checks['bus']=max(checks['bus'],float(np.maximum(-curt,0).max()))
        checks['bounds']=max(checks['bounds'],float(max(0,emin-en.min(),en.max()-emax,c.max()-flow,ds.max()-flow)))
        checks['overlap']=max(checks['overlap'],float(np.minimum(c,ds).max()))
        pc=float(prices@bp);ac=float(prices@(alpha*down+beta*up));ec=float(prices@u)
        rows.append(dict(date=b['date'],pid=b['pid'],plan=pc,adjust=ac,E=ec,total=pc+ac+5*ec,U=float(u.sum()),
            scheduled_energy=float(bp.sum()),executed_energy=float(ba.sum()),up=float(up.sum()),down=float(down.sum()),
            start=start,end=e,soc_mean=float(en.mean()),cycle=float((c+ds).sum()),calls=day_calls,skips=day_skips))
        if trace:traces.append(np.stack([b['L'],b['G'],b['fs'][0]['persistence'],b['fs'][0]['published'],bp,ba,c,ds,en,u,gf_exec]))
    sums={v:float(sum(row[v] for row in rows)) for v in ['plan','adjust','E','total','U','scheduled_energy','executed_energy','up','down','cycle']}
    sums.update(soc_mean=float(np.mean([row['soc_mean'] for row in rows])),checks=checks,calls=calls,skips=skips,update_opportunities=seen)
    assert max(checks[v] for v in ['soc','bus','bounds','state_innovation'])<1e-7
    assert abs(sums['total']-sums['plan']-sums['adjust']-5*sums['E'])<1e-7
    return sums,pd.DataFrame(rows),np.stack(traces) if trace else None

def allocation(cells):
    c={int(k,2):v['total'] for k,v in cells.items()}
    # Keys xyz are read as bits 2,1,0 respectively.
    phi=[]
    for bit in [2,1,0]:
        v=0
        for s in range(8):
            if s&(1<<bit):continue
            n=s.bit_count();v+=math.factorial(n)*math.factorial(2-n)/math.factorial(3)*(c[s|(1<<bit)]-c[s])
        phi.append(v)
    dividends={}
    for s in range(1,8):
        v=0;t=s
        while True:
            v+=(-1)**(s.bit_count()-t.bit_count())*c[t]
            if t==0:break
            t=(t-1)&s
        dividends[f'{s:03b}']=v
    assert abs(sum(phi)-(c[7]-c[0]))<1e-7
    return dict(phi=phi,dividends=dividends,baseline=c[0],full=c[7],difference=c[7]-c[0],reduction_pct=100*(c[0]-c[7])/c[0])

def suite(site=1,scale=1,alpha=.5,beta=1.5,label='base',gate=True):
    blocks,meta=dataset(site);folder=W/f'site{site}_{label}';folder.mkdir(exist_ok=True)
    cells={};t0=time.time()
    for x,y,z in itertools.product([0,1],repeat=3):
        key=f'{x}{y}{z}';s,days,tr=run(blocks,meta,x,y,z,prices=tariff(scale),alpha=alpha,beta=beta,gate=gate,trace=site==1 and label=='base')
        cells[key]=s;days.to_csv(folder/(key+'_days.csv'),index=False)
        if tr is not None:np.savez_compressed(folder/(key+'_trace.npz'),values=tr)
        print(site,label,key,round(s['total'],6),'skips',s['skips'],flush=True)
        json.dump(dict(meta=meta,cells=cells),open(folder/'partial.json','w'),indent=2)
    if gate:
        # Under persistence and fixed load forecasts, reissuing carries no new data or state information.
        for y in [0,1]:assert abs(cells[f'0{y}0']['total']-cells[f'0{y}1']['total'])<1e-7
    out=dict(meta=meta,config=dict(scale=scale,alpha=alpha,beta=beta,gate=gate),cells=cells,allocation=allocation(cells),seconds=time.time()-t0)
    json.dump(out,open(folder/'summary.json','w'),indent=2);return out

def mechanism():
    blocks,meta=dataset(1);folder=W/'mechanism';folder.mkdir(exist_ok=True);out={}
    configs={
        'raw_P_day':dict(x=0,y=1,z=0,gate=False,legacy=True),
        'raw_P_roll':dict(x=0,y=1,z=1,gate=False,legacy=True),
        'gated_P_roll':dict(x=0,y=1,z=1,gate=True),
        'eps_both_P_day':dict(x=0,y=1,z=0,gate=False,plan_eps=1e-6),
        'eps_both_P_roll':dict(x=0,y=1,z=1,gate=False,plan_eps=1e-6),
        'eps_zero_P_roll':dict(x=0,y=1,z=1,gate=False,adjust_eps=0),
        'mixed_EP':dict(x=1,y=1,z=1,adjust_source='persistence'),
        'mixed_PE':dict(x=0,y=1,z=1,adjust_source='published'),
        'lex_tight_C':dict(x=1,y=1,z=1,lex_tol=1e-9),
        'lex_loose_C':dict(x=1,y=1,z=1,lex_tol=1e-7),
    }
    for name,kw in configs.items():
        s,days,tr=run(blocks,meta,trace=True,**kw);out[name]=s;days.to_csv(folder/(name+'_days.csv'),index=False);np.savez_compressed(folder/(name+'_trace.npz'),values=tr)
        print(name,round(s['total'],6),s['checks'],flush=True);json.dump(out,open(folder/'summary.json','w'),indent=2)
    return out

if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='mechanism':mechanism()
    elif mode=='site':suite(site=int(sys.argv[2]))
    elif mode=='tariffs':
        for scale,name in [(0,'flat'),(.5,'low'),(1.5,'high')]:suite(scale=scale,label=name)
    elif mode=='rates':
        for a,b,name in [(.25,.75,'lowrate'),(1.,3.,'highrate')]:suite(alpha=a,beta=b,label=name)
