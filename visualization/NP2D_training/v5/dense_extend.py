"""Additional scattered RR maps: high object count without solid obstacle masses."""
from dense_search import *


def main():
    if (RUN/'scattered_extension.json').exists():raise RuntimeError('Extension already frozen')
    previous=read(RUN/'maps.json');old_digest=sha(RUN/'maps.json')
    cases=[];attempts=0
    while len(cases)<32:
        seed=2026112900+attempts;attempts+=1;rng=np.random.default_rng(seed)
        n=[36,40,44][attempts%3];obstacles=[]
        for trial in range(10000):
            w=rng.uniform(.045,.155,2)
            if max(w)/min(w)>2.5:continue
            c=rng.uniform(-.49+w/2,.49-w/2)
            row=dict(center=c.tolist(),widths=w.tolist())
            if any(interior(p,box(row,.012)) for p in [START,GOAL]):continue
            if any(all(abs(c[k]-r['center'][k])<.023 for k in range(2)) for r in obstacles):continue
            obstacles.append(row)
            if len(obstacles)==n:break
        free=1-rectangle_union_area(obstacles);groups=components(obstacles)
        if not .62<=free<=.77 or groups<14:continue
        if not any(blocked(START,GOAL,box(r)) for r in obstacles):continue
        ref=reference(obstacles)
        if ref is None or not .735<=ref['cost']<=.9 or len(ref['path'])<5:continue
        upper=reference(obstacles,1e-5)
        if upper is None or upper['cost']>ref['cost']*1.001:continue
        scene=dict(name=NAME,type='RandomRectangles',objective='defaultPathLength',
            maxTime=.8,dimensions=2,boundarySideLengths=[1,1],start=START,goal=GOAL,
            goalType='GoalState',collisionCheckResolution=5e-6,
            numObstacles=n,minSideLength=.001,maxSideLength=1.,fixedObstacles=obstacles,
            free_volume=free,freeSpaceVolume=free)
        case=dict(id='r%03d'%(len(previous)+len(cases)),geometry_seed=seed,scene=scene,
            reference=ref,reference_valid_clearance=upper,obstacle_components=groups,
            random_rectangles_only=True,family='scattered_many_objects')
        write(RUN/'maps'/case['id']/'map.json',case)
        ctx={k:v for k,v in scene.items() if k not in ['name','free_volume']}
        write(RUN/'maps'/case['id']/'context.json',{'context':{NAME:ctx}})
        cases.append(case)
        print('MAP',case['id'],n,round(free,3),groups,round(ref['cost'],4),flush=True)
    write(RUN/'scattered_extension.json',dict(previous_index_sha256=old_digest,
        reason='Keep a complex scattered RR appearance while avoiding one solid obstacle mass that prevents any early optimization',
        count=len(cases),cases=cases))
    write(RUN/'maps.json',previous+cases)


if __name__=='__main__':main()
