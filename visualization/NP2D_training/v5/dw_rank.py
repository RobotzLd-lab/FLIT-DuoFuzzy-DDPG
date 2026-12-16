"""Native DividingWalls map selection using unchanged visualizer timing and baselines."""
import argparse
import copy
import math
from pathlib import Path
import dense_search as ds
from map_search import BASE,ROOT,BUILD,read,write,sha
from np_gap_verify import dynamic,audit_rules

RUN=BASE/'runs/dw2_rank_v3_screen'
OLD=BASE/'runs/dw2_rules_v2'
NP=BASE/'runs/np2_gap_v3_n05_train'
NAME='defaultDividingWalls2D'
MODEL=OLD/'exports/ep000384.model'


def gate(rows,window):
    """User's ordering criterion; screening margins are preferences, not requirements."""
    l,e,f,r=rows
    return (all(x.get('valid') and x.get('covers_window') for x in rows)
        and dynamic(l) and all(x.get('first_time') is not None for x in [l,f,e])
        and l['first_time']<f['first_time']<e['first_time']
        and (r.get('first_time') is None or e['first_time']<r['first_time']))


def setup():
    ds.RUN,ds.NAME,ds.MODEL=RUN,NAME,MODEL
    if (RUN/'maps.json').exists():return
    before=read(NP/'demo/flit.json')
    write(RUN/'before/ompl/pdt/parameters/demo/visualization_demo.json',before)
    configs={}
    for label in ['flit','eit','fit','rrtconnect']:configs.update(read(NP/'demo'/(label+'.json'))['planner'])
    # Use the trained DW controller's native planner contract during feasibility.
    p=configs[ds.FLIT];p['options'].update(read(OLD/'config.json')['planner'])
    p['options'].pop('initialSuboptimalityFactor',None)
    p['report']['name']='FLIT* DW2D'
    write(RUN/'planner_configs.json',configs)
    locked=read(BASE/'runs/np2_gap_v3_screen/protected_sha256.json')
    for lock in [NP/'demo_selection_lock.json',BASE/'runs/np2_gap_v4_narrow_screen/delivery/manifest.json']:
        locked.update(read(lock)['artifacts'])
    for p in [ROOT/'visualization/NP2Duse.md',ROOT/'visualization/RR2Duse.md',MODEL,Path(str(MODEL)+'.json')]:locked[str(p)]=sha(p)
    write(RUN/'protected_sha256.json',locked)
    cases=[]
    original=read(OLD/'config.json')['scene']
    variants=[(4,[.05,.1,.05,.1],[.05,.03,.01,.01,.03,.05])]
    for walls,thick in [(4,[.05,.1,.05,.1]),(4,[.08]*4),(3,[.07,.1,.07]),(5,[.06]*5)]:
        for gaps,width in [(2,.04),(2,.025),(2,.015),(4,.02),(4,.01),(6,.01)]:
            variants.append((walls,thick,[width]*gaps))
    for walls,thick,widths in variants:
        s=copy.deepcopy(original);s.update(numWalls=walls,wallThicknesses=thick,numGaps=len(widths),gapWidths=widths,maxTime=.8,objective='defaultPathLength')
        s['free_volume']=s['freeSpaceVolume']=1-sum(thick)*(1-sum(widths))
        xl=1/(walls+1)-.5-thick[0]/2-1e-5;xr=walls/(walls+1)-.5+thick[-1]/2+1e-5
        refs=[]
        for j,gap in enumerate(widths):
            center=(j+1)/(len(widths)+1)-.5
            y=max(center-gap/2+1e-5,min(0.,center+gap/2-1e-5))
            path=[s['start'],[xl,y],[xr,y],s['goal']]
            refs.append(dict(path=path,cost=sum(math.dist(a,b) for a,b in zip(path,path[1:]))))
        ref=min(refs,key=lambda x:x['cost'])
        c=dict(id='d%02d'%len(cases),scene=s,reference=ref,reference_valid_clearance=ref)
        cases.append(c);write(RUN/'maps'/c['id']/'map.json',c)
        write(RUN/'maps'/c['id']/'context.json',{'context':{NAME:{k:v for k,v in s.items() if k not in ['name','free_volume']}}})
    write(RUN/'maps.json',cases)
    write(RUN/'protocol.json',dict(target='Strict first-solution ranking FLIT > FIT > EIT > RRTC',
        rule='Solved beats unsolved; smaller first solution time wins; two unsolved planners are tied',
        model=str(MODEL),model_sha256=sha(MODEL),role='Frozen previously trained DW policy; map feasibility, no new training claimed',
        common_seed_and_map=True,window=.25,baselines_unchanged=True,production_code_unchanged=True,
        selected_demonstration_not_general_benchmark=True))


def probe(c,p,seed,panel='screen',window=.25,repeat=None):
    return ds.probe(c,p,seed,panel=panel,window=window,repeat=repeat)


def screen(ids,seeds,window):
    cases=read(RUN/'maps.json')
    for id in ids:
        c=next(c for c in cases if c['id']==id)
        for seed in seeds:
            f=probe(c,ds.PLANNERS[2],seed,window=window)
            print('FIT',id,seed,f.get('first_time'),f.get('valid'),flush=True)
            if not f.get('valid') or f.get('first_time') is None or f['first_time']>window*.85:continue
            l=probe(c,ds.FLIT,seed,window=window)
            print('FLIT',id,seed,l.get('first_time'),l.get('B_values'),l.get('error','')[-100:],flush=True)
            if not dynamic(l) or l.get('first_time') is None or l['first_time']>.10 or f['first_time']-l['first_time']<.03 or f['first_time']<2*l['first_time']:continue
            e=probe(c,ds.PLANNERS[1],seed,window=window)
            print('EIT',id,seed,e.get('first_time'),flush=True)
            if not e.get('valid') or e.get('first_time') is None or e['first_time']-f['first_time']<.01:continue
            r=probe(c,ds.PLANNERS[3],seed,window=window)
            rows=[l,e,f,r];ok=gate(rows,window)
            print('JOINT',id,seed,[x.get('first_time') for x in rows],ok,flush=True)
            if ok:
                write(RUN/'candidate.json',dict(map=c,seed=seed,window=window,rows=rows,passed=True,model=str(MODEL)))
                return


def verify():
    chosen=read(RUN/'candidate.json');c=chosen['map'];window=chosen['window'];seed=chosen['seed'];reps=[]
    for rep in range(5):
        rows=[probe(c,p,seed,panel='validation',window=window,repeat=rep) for p in ds.PLANNERS]
        trace=next((RUN/'validation'/c['id']).glob(ds.FLIT+'_s%d_repeat%d_*/trace.json'%(seed,rep)))
        audit=audit_rules(read(trace),read(MODEL),window)
        reps.append(dict(repeat=rep,rows=rows,passed=gate(rows,window),rule_audit=audit))
        write(RUN/'verification.json',dict(candidate=chosen,repetitions=reps,all_passed=len(reps)==5 and all(r['passed'] for r in reps)))
        print('REPEAT',rep,[x.get('first_time') for x in rows],reps[-1]['passed'],flush=True)
        if not reps[-1]['passed']:raise RuntimeError('Repeated ranking failed')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['screen','verify'])
    p.add_argument('--maps',nargs='+',default=['d00','d01','d02','d03'])
    p.add_argument('--seeds',type=int,nargs='+',default=list(range(231000,231008)))
    p.add_argument('--window',type=float,default=.25)
    a=p.parse_args();setup()
    if a.action=='screen':screen(a.maps,a.seeds,a.window)
    else:verify()
