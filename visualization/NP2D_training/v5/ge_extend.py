"""Append narrower native GE candidates without changing existing frozen cases."""
import copy
import ge_rank as g

def main():
 g.setup();cases=g.read(g.RUN/'maps.json')
 if len(cases)>19:return
 for outer,inner in [(.5,.3),(.6,.4)]:
  for gap in [.006,.01,.015]:
   s=copy.deepcopy(cases[0]['scene']);s.update(goalOutsideWidth=outer,goalInsideWidth=inner,goalGapWidth=gap,start=[-.4,-.25])
   obs=g.obstacles(s);s['free_volume']=s['freeSpaceVolume']=1-g.rectangle_union_area(obs)
   ref=g.reference(obs,1e-5,start=s['start'],goal=s['goal']);assert ref
   ref['role']='Positive-clearance visibility graph reference, not a FLIT result'
   c=dict(id='g%02d'%len(cases),scene=s,obstacles=obs,reference=ref,reference_valid_clearance=ref);cases.append(c)
   g.write(g.RUN/'maps'/c['id']/'map.json',c);g.write(g.RUN/'maps'/c['id']/'context.json',{'context':{g.NAME:{k:v for k,v in s.items() if k not in ['name','free_volume']}}})
 g.write(g.RUN/'maps.json',cases);print('Native GE maps:',len(cases))

if __name__=='__main__':main()
