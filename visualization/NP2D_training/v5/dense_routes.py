"""Random rectangles with three reserved, curved routes; no dividing wall."""
from dense_search import *


if __name__=='__main__':
    if (RUN/'route_rich_extension.json').exists():raise RuntimeError('Extension already frozen')
    old=read(RUN/'maps.json');previous_hash=sha(RUN/'maps.json');cases=[];attempts=0
    while len(cases)<24:
        seed=2026120900+attempts;attempts+=1;rng=np.random.default_rng(seed)
        short=[START,[-.08,.11],[.08,.23],[.29,.28],GOAL]
        upper=[START,[-.20,.28],[.02,.44],[.38,.47],GOAL]
        lower=[START,[.02,-.28],[.36,-.27],[.455,.21],GOAL]
        n=[36,40,44][attempts%3];obs=[]
        for trial in range(20000):
            w=rng.uniform(.055,.18,2)
            if max(w)/min(w)>2.5:continue
            c=rng.uniform(-.49+w/2,.49-w/2);row=dict(center=c.tolist(),widths=w.tolist())
            if any(blocked(a,b,box(row,margin)) for path,margin in [(short,.006),(upper,.02),(lower,.02)] for a,b in zip(path,path[1:])):continue
            if any(all(abs(c[k]-r['center'][k])<.025 for k in range(2)) for r in obs):continue
            obs.append(row)
            if len(obs)==n:break
        if len(obs)!=n:continue
        free=1-rectangle_union_area(obs);groups=components(obs)
        if not .50<=free<=.80 or groups<8:continue
        if not any(blocked(START,GOAL,box(r)) for r in obs):continue
        ref=reference(obs)
        if ref is None or not .735<=ref['cost']<=.83 or len(ref['path'])<4:continue
        positive=reference(obs,1e-5)
        if positive is None or positive['cost']>ref['cost']*1.001:continue
        scene=dict(name=NAME,type='RandomRectangles',objective='defaultPathLength',maxTime=.8,
            dimensions=2,boundarySideLengths=[1,1],start=START,goal=GOAL,goalType='GoalState',
            collisionCheckResolution=5e-6,numObstacles=n,minSideLength=.001,maxSideLength=1.,
            fixedObstacles=obs,free_volume=free,freeSpaceVolume=free)
        case=dict(id='r%03d'%(len(old)+len(cases)),geometry_seed=seed,scene=scene,
            reference=ref,reference_valid_clearance=positive,obstacle_components=groups,
            random_rectangles_only=True,family='random_rectangles_reserved_curved_routes',
            reserved_routes=dict(short=short,upper=upper,lower=lower))
        write(RUN/'maps'/case['id']/'map.json',case)
        context={k:v for k,v in scene.items() if k not in ['name','free_volume']}
        write(RUN/'maps'/case['id']/'context.json',{'context':{NAME:context}})
        cases.append(case)
        print('MAP',case['id'],n,round(free,3),groups,round(ref['cost'],4),flush=True)
    write(RUN/'route_rich_extension.json',dict(previous_index_sha256=previous_hash,cases=cases,
        reason='Preserve genuinely distinct feasible curved routes in scattered RR obstacles; no tall wall, single passage, or goal enclosure'))
    write(RUN/'maps.json',old+cases)
