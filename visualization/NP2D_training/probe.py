"""Map/initial-batch development probes; no training or policy selection."""
import sys
import json
from pathlib import Path
BASE = Path(__file__).resolve().parent
ROOT = next(parent for parent in BASE.parents
            if (parent/'ompl/pdt').is_dir() and (parent/'ddpg_training').is_dir())
sys.path[:0] = [str(BASE.parent), str(ROOT)]
from ddpg_training.src import runtime

runtime.BUILD = BASE/'build'
(runtime.BUILD/'paper_training_worker').symlink_to('np2_worker') if not (runtime.BUILD/'paper_training_worker').exists() else None


def config(width=.025, offset=.18, initial=20, horizon=.15):
    scene=dict(name='defaultNarrowPassage2D',type='NarrowPassage',objective='PathLength',
        dimensions=2,boundarySideLengths=[1,1],start=[-.35,-.10],goal=[.35,-.10],
        goalType='GoalState',collisionCheckResolution=5e-6,maxTime=horizon,
        wallThickness=.20,wallOffset=0.,passageWidth=width,passageOffset=offset,
        free_volume=1-.20*(1-width))
    planner=dict(initialBatchSize=initial,numInitialCollisionChecks=15,radiusFactor=1.001,
        rgg_eta=1.1,enablePruning=True)
    return dict(scene=scene,planner=planner,network={'tsk_K':[1,3.5,6]})


def context_file(cfg,path):
    ctx={k:v for k,v in cfg['scene'].items() if k not in ('name','free_volume')}
    ctx['objective']='defaultPathLength'
    value=dict(experiment=dict(context=cfg['scene']['name'],loadDefaultContextConfig=False,
        loadDefaultPlannerConfig=False,loadDefaultObjectiveConfig=False,loadDefaultReportConfig=False),
        context={cfg['scene']['name']:ctx},objective={'defaultPathLength':{'type':'PathLength','solvedCost':0.0}},log={'level':'error'})
    path.write_text(json.dumps(value,indent=2)+'\n')
    return path


class Constant:
    def __init__(self,value): self.value=value
    def action(self,*args): return self.value


def legacy_main():
    out=BASE/'map_probes';out.mkdir(exist_ok=True)
    rows=[]
    for width in (.02,.035):
        cfg=config(width=width)
        path=context_file(cfg,out/('context_%s.json'%width))
        for seed in range(81230,81234):
            result=runtime.episode(cfg,seed,{'B':Constant(55),'K':Constant(2.0)},0,
                {'B_lookup_seconds':1e-6,'K_lookup_seconds':1e-6},out/('%s_%s.log'%(width,seed)),path,False)
            (out/('%s_%s.json'%(width,seed))).write_text(json.dumps(result))
            first=result['solutions'][0]['time'] if result['solutions'] else None
            row=dict(width=width,seed=seed,solved=bool(first),first=first,
                B=result['B_calls'],K=result['K_calls'],updates=len(result['solutions']),
                B_before=sum(d['kind']=='B' and (first is None or d['time']<first) for d in result['trace']))
            rows.append(row);print(json.dumps(row),flush=True)
    (out/'summary.json').write_text(json.dumps(rows,indent=2))


SCENES = {'NP2D': 'defaultNarrowPassage2D', 'DW2D': 'defaultDividingWalls2D',
          'GE2D': 'defaultGoalEnclosure2D', 'RR2D': 'defaultRandomRectangles2D'}


def rectangle_union_area(obstacles):
    """Exact sweep of clipped axis-aligned rectangles; overlaps counted once."""
    boxes = [(max(-.5, c[0]-w[0]/2), min(.5, c[0]+w[0]/2),
              max(-.5, c[1]-w[1]/2), min(.5, c[1]+w[1]/2))
             for c, w in [(r['center'], r['widths']) for r in obstacles]]
    xs = sorted({x for a,b,_,_ in boxes for x in (a,b)})
    area = 0.
    for left, right in zip(xs, xs[1:]):
        segments = sorted((c,d) for a,b,c,d in boxes if a < right and b > left)
        total = 0.; end = -.5
        for a,b in segments:
            total += max(0., b-max(a,end)); end = max(end,b)
        area += (right-left)*total
    return area


def scene_config(scene, horizon, variant=0):
    import numpy as np
    if scene == 'NP2D':
        return config(width=.03, offset=.18, initial=20, horizon=horizon)
    filename = {'DW2D': 'dividing_walls', 'GE2D': 'goal_enclosure', 'RR2D': 'random_rectangles'}[scene]
    name = SCENES[scene]
    geometry = json.loads((ROOT/('ompl/pdt/parameters/defaults/contexts/default_'+filename+'.json')).read_text())['context'][name]
    geometry.update(name=name, objective='PathLength', maxTime=horizon)
    if scene == 'DW2D':
        if variant:
            geometry.update(numWalls=3, wallThicknesses=[.06,.08,.06], numGaps=2, gapWidths=[.04,.06])
        volume = 1-sum(geometry['wallThicknesses'])*(1-sum(geometry['gapWidths']))
    elif scene == 'GE2D':
        if variant:
            geometry.update(goalOutsideWidth=.36, goalInsideWidth=.20, goalGapWidth=.06)
        outer,inner,gap = [geometry[k] for k in ['goalOutsideWidth','goalInsideWidth','goalGapWidth']]
        volume = 1-outer**2+inner**2+(outer-inner)/2*gap
    else:
        # Geometry RNG is separate from all planner seeds and saved explicitly.
        rng = np.random.default_rng(2026111704)
        count, low, high = (30,.15,.20) if not variant else (22,.06,.16)
        obstacles = []
        while len(obstacles) < count:
            center, widths = rng.uniform(-.5,.5,2), rng.uniform(low,high,2)
            if any(np.all(np.abs(np.array(point)-center) <= widths/2+.015)
                   for point in [geometry['start'],geometry['goal']]):
                continue
            obstacles.append(dict(center=center.tolist(), widths=widths.tolist()))
        geometry.update(numObstacles=count,minSideLength=low,maxSideLength=high,fixedObstacles=obstacles)
        volume = 1-rectangle_union_area(obstacles)
    geometry.update(free_volume=volume, freeSpaceVolume=volume)
    return dict(scene=geometry, planner=config()['planner'],network={'tsk_K':[1,3.5,6]})


def geometry_check(cfg, run):
    import numpy as np
    import subprocess
    from NP2D_training.train import write
    scene=cfg['scene'];ctx=context_file(cfg,run/'native_context.json')
    points=[scene['start'],scene['goal']]+np.random.default_rng(1704).uniform(-.5,.5,(400,2)).tolist()
    if scene['type']=='GoalEnclosure':
        gx,gy=scene['goal'];mid=(scene['goalOutsideWidth']+scene['goalInsideWidth'])/4
        points += [[gx+mid,0],[gx-mid,gy],[gx,gy+mid]]
    elif scene['type']=='RandomRectangles':
        points += [r['center'] for r in scene['fixedObstacles']]
    def valid(point):
        x,y=point
        if scene['type']=='DividingWalls':
            wall=any(abs(x-((i+1)/(scene['numWalls']+1)-.5))<=w/2 for i,w in enumerate(scene['wallThicknesses']))
            gap=any(abs(y-((i+1)/(scene['numGaps']+1)-.5))<=w/2 for i,w in enumerate(scene['gapWidths']))
            return not wall or gap
        if scene['type']=='GoalEnclosure':
            gx,gy=scene['goal'];outer=scene['goalOutsideWidth'];inner=scene['goalInsideWidth'];gap=scene['goalGapWidth']
            blocked=abs(x-gx)<=outer/2 and abs(y-gy)<=outer/2
            inside=abs(x-gx)<=inner/2 and abs(y-gy)<=inner/2
            entrance=gx+inner/2<=x<=gx+outer/2 and abs(y)<=gap/2
            return not blocked or inside or entrance
        return not any(np.all(np.abs(np.asarray(point)-r['center'])<=np.asarray(r['widths'])/2) for r in scene['fixedObstacles'])
    request=dict(scene=scene,planner=cfg['planner'],mode='geometry',seed=71000,
        native_context_config=str(ctx),probe_states=points,probe_motions=[[scene['start'],scene['goal']]])
    proc=subprocess.run([str(BASE/'build/np2_worker')],input=json.dumps(request)+'\n',capture_output=True,text=True,check=True)
    actual=json.loads(proc.stdout);expected=[bool(valid(p)) for p in points]
    assert actual['dimension']==2 and actual['states']==expected and expected[:2]==[True,True]
    write(run/'preflight/geometry_contract.json',dict(dimension=2,points=len(points),all_native_states_match=True,
        start_goal_valid=True,straight_motion_valid=actual['motions'][0],free_volume=scene['free_volume']))


def prepare(scene, run):
    import numpy as np
    from NP2D_training.v2.rules import calibrate
    from NP2D_training.train import write, sha
    out = run/'preflight'; out.mkdir(parents=True, exist_ok=True)
    if (run/'scene.json').exists():
        raise RuntimeError('Frozen scene already exists; use a fresh run for a changed map')
    all_rows=[]; chosen=None
    for variant in (0,1):
        candidate=[]
        for horizon in (.8,1.5,3.):
            cfg=scene_config(scene,horizon,variant)
            ctx=context_file(cfg,out/'probe_context.json')
            for control,(B,K) in enumerate([(80.,2.),(150.,4.)]):
                for seed in range(71000,71004):
                    key='%s_%s_%s_%s'%(variant,horizon,control,seed)
                    result=runtime.episode(cfg,seed,{'B':Constant(B),'K':Constant(K)},0,
                        {'B_lookup_seconds':1e-6,'K_lookup_seconds':1e-6},out/(key+'.log'),ctx,False)
                    write(out/(key+'.json'),result)
                    first=result['solutions'][0]['time'] if result['solutions'] else None
                    row=dict(variant=variant,budget=horizon,control=[B,K],seed=seed,
                             success=first is not None,valid=result['valid'],B_calls=result['B_calls'],
                             K_calls=result['K_calls'],first=first,
                             B_before=sum(e['kind']=='B' and (first is None or e['time']<first) for e in result['trace']))
                    candidate.append(row);all_rows.append(row)
                    print('PROBE',scene,json.dumps(row),flush=True)
        groups=[]
        for H in (.8,1.5,3.):
            rows=[r for r in candidate if r['budget']==H]
            calls=float(np.median([r['B_calls'] for r in rows]))
            groups.append(dict(budget=H,successes=sum(r['success'] for r in rows),median_B_calls=calls,
                               rank=(sum(r['success'] for r in rows),6<=calls<=12,-abs(calls-8))))
        best=max(groups,key=lambda r:r['rank'])
        if best['successes']>=7 and best['median_B_calls']>=6:
            chosen=(variant,best); break
    if chosen is None:
        write(out/'budget_summary.json',dict(probes=all_rows,status='no_qualified_map'))
        raise RuntimeError('No stable map/budget with sufficient real decisions')
    variant,best=chosen;cfg=scene_config(scene,best['budget'],variant)
    geometry_check(cfg,run)
    observations={k:[] for k in ('B','K')}
    for p in out.glob('%s_%s_*.json'%(variant,best['budget'])):
        for event in json.loads(p.read_text())['trace']:
            observations[event['kind']].append(event['observation'])
    calibration={k:calibrate(v) for k,v in observations.items()}
    write(run/'scene.json',dict(scene=scene,variant=variant,base_config=cfg,calibration=calibration,
                              map_rng_seed=2026111704 if scene=='RR2D' else None))
    context_file(cfg,run/'native_context.json')
    context={k:v for k,v in cfg['scene'].items() if k not in ('name','free_volume')}
    context['objective']='defaultPathLength'
    write(run/'deployment_context.json',dict(context={cfg['scene']['name']:context}))
    write(out/'budget_summary.json',dict(probes=all_rows,selected=best,variant=variant,
          geometry_sha256=sha(run/'deployment_context.json'),
          free_volume=cfg['scene']['free_volume'],
          inputs={k:dict(count=len(v),min=np.min(v,axis=0).tolist(),max=np.max(v,axis=0).tolist(),
                        quantiles=np.quantile(v,[.05,.5,.95],axis=0).tolist(),
                        local_zero_fraction=float(np.mean(np.asarray(v)[:,1]==0))) for k,v in observations.items()}))
    print('FROZEN',scene,best,flush=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--scene',choices=list(SCENES))
    parser.add_argument('--run')
    args=parser.parse_args()
    if args.scene:
        if not args.run: parser.error('--run is required with --scene')
        run=BASE/'runs'/args.run;run.mkdir(parents=True,exist_ok=True)
        prepare(args.scene,run)
    else:
        legacy_main()
