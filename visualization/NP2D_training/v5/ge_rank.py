"""GE first-solution time AND first-incumbent cost selection. Real GUI traces only."""
import argparse,copy,math,shutil
from pathlib import Path
import dense_search as ds
import dw_rank as dw
from map_search import BASE,ROOT,BUILD,read,write,sha,rectangle,reference,rectangle_union_area
from np_gap_verify import dynamic,audit_rules
RUN=BASE/'runs/ge2_firstcost_v3_screen'
OLD=BASE/'runs/ge2_rules_v2'
PREV=BASE/'runs/dw2_staggered_v4_screen'
NAME='defaultGoalEnclosure2D'
MODEL=OLD/'exports/ep000256.model'

def obstacles(s):
    x=s['goal'][0];o=s['goalOutsideWidth']/2;i=s['goalInsideWidth']/2;g=s['goalGapWidth']/2
    return [rectangle(x-o,x-i,-o,o),rectangle(x-i,x+o,i,o),rectangle(x-i,x+o,-o,-i),rectangle(x+i,x+o,g,i),rectangle(x+i,x+o,-i,-g)]

def setup():
    ds.RUN,ds.NAME,ds.MODEL=RUN,NAME,MODEL
    if (RUN/'maps.json').exists():return
    write(RUN/'before/ompl/pdt/parameters/demo/visualization_demo.json',read(PREV/'delivery/demo/flit.json'))
    cfgs=read(PREV/'planner_configs.json');cfgs[ds.FLIT]['options'].update(read(OLD/'config.json')['planner']);cfgs[ds.FLIT]['report']['name']='FLIT* GE2D'
    write(RUN/'planner_configs.json',cfgs)
    protected=read(PREV/'protected_sha256.json');protected.update(read(PREV/'delivery/manifest.json')['artifacts'])
    for p in [MODEL,Path(str(MODEL)+'.json')]:protected[str(p)]=sha(p)
    write(RUN/'protected_sha256.json',protected)
    cases=[]
    variants=[(.25,.20,.10,0.)]
    for outer,inner,gaps in [(.36,.20,[.025,.05]),(.50,.30,[.02,.04]),(.60,.40,[.02,.04])]:
      for gap in gaps:
       for y in [-.20,-.32,0.]:variants.append((outer,inner,gap,y))
    for outer,inner,gap,y in variants:
        s=copy.deepcopy(read(OLD/'config.json')['scene']);s.update(goalOutsideWidth=outer,goalInsideWidth=inner,goalGapWidth=gap,start=[-.4,y],objective='defaultPathLength')
        obs=obstacles(s);s['free_volume']=s['freeSpaceVolume']=1-rectangle_union_area(obs)
        ref=reference(obs,1e-5,start=s['start'],goal=s['goal']);assert ref
        ref['role']='Positive-clearance visibility graph reference; native validation required'
        c=dict(id='g%02d'%len(cases),scene=s,obstacles=obs,reference=ref,reference_valid_clearance=ref)
        cases.append(c);write(RUN/'maps'/c['id']/'map.json',c)
        write(RUN/'maps'/c['id']/'context.json',{'context':{NAME:{k:v for k,v in s.items() if k not in ['name','free_volume']}}})
    write(RUN/'maps.json',cases)
    write(RUN/'protocol.json',dict(target='FLIT < FIT < EIT < RRTC first solution time, solved beats unsolved; FLIT first cost strictly below every solved baseline first cost',
        cost_metric='First finite-cost valid displayed path; never substitute an improved incumbent or final cost',
        unsolved='Cost is unavailable for an unsolved planner, not a numeric comparison; EIT/RRTC both unsolved is a tie, not strict order',
        common_map_seed_window=True,model=str(MODEL),model_sha256=sha(MODEL),new_training_performed=False,
        preserved_algorithm_implementations_and_baseline_parameters=True,selected_demo_not_general_benchmark=True,
        screening_preferences=dict(flit_fit_delay=.02,fit_eit_delay=.02,fit_eit_ratio=1.2,flit_first_cost_max_ratio=.95)))

def probe(c,p,seed,window=.3,panel='screen',repeat=None):
    return ds.probe(c,p,seed,window=window,panel=panel,repeat=repeat)

def display_dynamic(row):
    values=row.get('B_values',[])
    return (row.get('valid') and row.get('covers_window') and len(set(values))>=3
        and row.get('B_span',0)>=30 and row['B_span']/max(min(values),1)>=.10
        and row.get('psi_span',0)>=.3 and row.get('distinct_K',0)>=3)

def gate(rows,window):
    l,e,f,r=rows
    return (all(x.get('valid') and x.get('covers_window') and x.get('first_time') is not None for x in rows)
        and display_dynamic(l) and l['first_time']<f['first_time']<e['first_time']<r['first_time']
        and all(l['first_cost']<x['first_cost']-1e-9 for x in [f,e,r]))

def screen(ids,seeds,window):
    for ident in ids:
      c=read(RUN/'maps'/ident/'map.json')
      for seed in seeds:
        l=probe(c,ds.FLIT,seed,window)
        print('FLIT',ident,seed,l.get('first_time'),l.get('first_cost'),l.get('B_values'),l.get('error','')[-100:],flush=True)
        if not dynamic(l) or l.get('first_time') is None or l['first_time']>.14:continue
        f=probe(c,ds.PLANNERS[2],seed,window)
        print('FIT',ident,seed,f.get('first_time'),f.get('first_cost'),f.get('valid'),flush=True)
        if not f.get('valid') or f.get('first_time') is None or f['first_time']-l['first_time']<.02 or l['first_cost']>f['first_cost']*.95:continue
        e=probe(c,ds.PLANNERS[1],seed,window)
        print('EIT',ident,seed,e.get('first_time'),e.get('first_cost'),e.get('valid'),flush=True)
        if not e.get('valid') or e.get('first_time') is None or e['first_time']-f['first_time']<.02 or e['first_time']<f['first_time']*1.2 or l['first_cost']>e['first_cost']*.95:continue
        r=probe(c,ds.PLANNERS[3],seed,window);rows=[l,e,f,r];ok=gate(rows,window)
        print('JOINT',ident,seed,[(x.get('first_time'),x.get('first_cost')) for x in rows],ok,flush=True)
        if ok:
            write(RUN/'candidate.json',dict(map=c,seed=seed,window=window,rows=rows,passed=True,model=str(MODEL)));return

def verify():
    chosen=read(RUN/'candidate.json');c=chosen['map'];seed=chosen['seed'];window=chosen['window'];reps=[]
    for rep in range(5):
        rows=[probe(c,p,seed,window,panel='validation',repeat=rep) for p in ds.PLANNERS]
        trace=next((RUN/'validation'/c['id']).glob(ds.FLIT+'_s%d_repeat%d_*/trace.json'%(seed,rep)))
        audit=audit_rules(read(trace),read(MODEL),window)
        cost_comparisons=[dict(planner=r['planner'],flit_first_cost=rows[0].get('first_cost'),baseline_first_cost=r.get('first_cost'),baseline_final_cost=r['events'][-1]['cost'] if r.get('events') else None) for r in rows[1:]]
        reps.append(dict(repeat=rep,rows=rows,passed=gate(rows,window),rule_audit=audit,cost_comparisons=cost_comparisons))
        write(RUN/'verification.json',dict(candidate=chosen,repetitions=reps,all_passed=len(reps)==5 and all(x['passed'] for x in reps)))
        print('REPEAT',rep,[(r.get('first_time'),r.get('first_cost')) for r in rows],reps[-1]['passed'],flush=True)
        if not reps[-1]['passed']:raise RuntimeError('First-solution time/cost joint requirement failed')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['setup','screen','verify']);p.add_argument('--maps',nargs='+',default=['g01','g07','g13']);p.add_argument('--seeds',type=int,nargs='+',default=list(range(241000,241008)));p.add_argument('--window',type=float,default=.3)
    a=p.parse_args();setup()
    if a.action=='screen':screen(a.maps,a.seeds,a.window)
    elif a.action=='verify':verify()
