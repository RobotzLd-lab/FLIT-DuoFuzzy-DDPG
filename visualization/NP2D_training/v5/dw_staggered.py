"""Narrow, individually staggered DW walls using the fixed-rectangle backend."""
import argparse,copy,itertools,math,shutil,json,subprocess
from pathlib import Path
import dw_rank as d
from map_search import BASE,ROOT,read,write,sha,rectangle,rectangle_union_area
RUN=BASE/'runs/dw2_staggered_v4_screen'
PREV=BASE/'runs/dw2_rank_v3_screen'
NAME='staggeredDividingWalls2D'
MODEL=d.MODEL

def setup():
    d.RUN=d.ds.RUN=RUN;d.NAME=d.ds.NAME=NAME;d.ds.MODEL=MODEL
    if (RUN/'maps.json').exists():return
    write(RUN/'before/ompl/pdt/parameters/demo/visualization_demo.json',read(PREV/'before/ompl/pdt/parameters/demo/visualization_demo.json'))
    write(RUN/'planner_configs.json',read(PREV/'planner_configs.json'))
    protected=read(PREV/'protected_sha256.json');protected.update(read(PREV/'delivery/manifest.json')['artifacts'])
    write(RUN/'protected_sha256.json',protected)
    shutil.copy2(ROOT/'visualization/DW2Duse.md',RUN/'previous_DW2Duse.md')
    patterns=[
        [[-.26,.12],[-.10,.29],[-.25,.09],[-.09,.26]],
        [[-.22,.13],[-.12,.24],[-.23,.12],[-.11,.25]],
        [[-.27,.08],[-.06,.30],[-.25,.09],[-.08,.28]],
        [[-.24,.16],[-.11,.28],[-.26,.12],[-.08,.24]],
    ]
    cases=[]
    for width in [.025,.020,.015]:
      for centers in patterns:
        thickness=[.05,.10,.05,.10];walls=[];obstacles=[]
        for i,(w,ys) in enumerate(zip(thickness,centers)):
            x=(i+1)/5-.5;walls.append(dict(x=x,thickness=w,gap_centers=ys,gap_width=width))
            lo=-.5
            for y in ys:
                obstacles.append(rectangle(x-w/2,x+w/2,lo,y-width/2));lo=y+width/2
            obstacles.append(rectangle(x-w/2,x+w/2,lo,.5))
        s=dict(name=NAME,type='RandomRectangles',objective='defaultPathLength',maxTime=.8,dimensions=2,boundarySideLengths=[1,1],start=[-.45,0],goal=[.45,0],goalType='GoalState',collisionCheckResolution=5e-6,numObstacles=len(obstacles),minSideLength=.001,maxSideLength=1.,fixedObstacles=obstacles)
        s['free_volume']=s['freeSpaceVolume']=1-rectangle_union_area(obstacles)
        refs=[]
        for choice in itertools.product([0,1],repeat=4):
            path=[s['start']]
            for w,j in zip(walls,choice):
                x,y,t=w['x'],w['gap_centers'][j],w['thickness']
                path.extend([[x-t/2-1e-5,y],[x+t/2+1e-5,y]])
            path.append(s['goal']);refs.append(dict(path=path,cost=sum(math.dist(a,b) for a,b in zip(path,path[1:]))))
        ref=min(refs,key=lambda x:x['cost']);ref['role']='Collision-valid gap-center reference, not an optimality claim'
        c=dict(id='s%02d'%len(cases),scene=s,walls=walls,reference=ref,reference_valid_clearance=ref,geometry='Dividing walls with individually staggered narrow openings; fixed-rectangle backend')
        cases.append(c);write(RUN/'maps'/c['id']/'map.json',c)
        write(RUN/'maps'/c['id']/'context.json',{'context':{NAME:{k:v for k,v in s.items() if k not in ['name','free_volume']}}})
    write(RUN/'maps.json',cases)
    write(RUN/'protocol.json',dict(target='FLIT < FIT < EIT < RRTC first solution time; solved beats unsolved',backend='RandomRectangles fixedObstacles; deliberately arranged DW geometry, not randomly generated RR',gap_widths=[.025,.020,.015],old_gap_width=.04,model=str(MODEL),model_sha256=sha(MODEL),new_training_performed=False,unchanged_baselines=True,common_seed_map_window=True,selected_demonstration_not_general_benchmark=True))

def screen(ids,seeds,window):
    cases=read(RUN/'maps.json')
    for ident in ids:
      c=next(x for x in cases if x['id']==ident)
      for seed in seeds:
        f=d.probe(c,d.ds.PLANNERS[2],seed,window=window)
        print('FIT',ident,seed,f.get('first_time'),f.get('valid'),f.get('error','')[-150:],flush=True)
        if not f.get('valid') or f.get('first_time') is None:continue
        l=d.probe(c,d.ds.FLIT,seed,window=window)
        print('FLIT',ident,seed,l.get('first_time'),l.get('B_values'),l.get('error','')[-150:],flush=True)
        if not d.dynamic(l) or l.get('first_time') is None or f['first_time']-l['first_time']<.025:continue
        e=d.probe(c,d.ds.PLANNERS[1],seed,window=window)
        print('EIT',ident,seed,e.get('first_time'),e.get('valid'),flush=True)
        if not e.get('valid') or e.get('first_time') is None or e['first_time']-f['first_time']<.025 or e['first_time']<f['first_time']*1.25:continue
        r=d.probe(c,d.ds.PLANNERS[3],seed,window=window);rows=[l,e,f,r]
        ok=d.gate(rows,window)
        print('JOINT',ident,seed,[x.get('first_time') for x in rows],ok,flush=True)
        if ok:
            write(RUN/'candidate.json',dict(map=c,seed=seed,window=window,rows=rows,passed=True,model=str(MODEL)));return

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['screen','verify','setup']);p.add_argument('--maps',nargs='+',default=['s00','s01','s02','s03']);p.add_argument('--seeds',type=int,nargs='+',default=[231004]+list(range(232000,232012)));p.add_argument('--window',type=float,default=.4)
    a=p.parse_args();setup()
    if a.action=='screen':screen(a.maps,a.seeds,a.window)
    elif a.action=='verify':d.verify()
