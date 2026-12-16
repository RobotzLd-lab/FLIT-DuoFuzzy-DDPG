"""Registered multi-wall geometry must survive freezing and resume unchanged."""
import copy
from pathlib import Path
import tempfile
import unittest

from ddpg_training.src import evaluation, dw4
from ddpg_training.src.common import BASE, config, context_fields, write


class DW4Tests(unittest.TestCase):
    def test_freeze_uses_dividing_walls_fields_and_original_training_budget(self):
        cfg=config(BASE/'configs/dw4_fuzzy_ddpg_v1.json')
        frozen=evaluation.freeze_benchmark(cfg)
        scene=frozen['source']['context']['defaultDividingWalls4D']
        for key in context_fields('DividingWalls'):
            self.assertEqual(scene[key],cfg['scene'][key])
        self.assertEqual(frozen['source']['experiment']['context'],'defaultDividingWalls4D')
        self.assertNotIn('passageWidth',scene)
        self.assertAlmostEqual(cfg['scene']['free_volume'],
            1-sum(scene['wallThicknesses'])*(1-sum(scene['gapWidths'])))
        self.assertEqual(cfg['reward']['distance_lower_bound'],.9)

    def test_changed_walls_gaps_query_volume_or_training_horizon_are_rejected(self):
        cfg=config(BASE/'configs/dw4_fuzzy_ddpg_v1.json')
        changes=[('scene','numWalls',2),('scene','wallThicknesses',[.05,.05,.05]),
                 ('scene','numGaps',5),('scene','gapWidths',[.05,.03,.015,.015,.03,.05]),
                 ('scene','free_volume',.807),('scene','start',[-.2,0,0,0]),
                 ('scene','maxTime',1.),('learning','discount_budget_seconds',1.)]
        with tempfile.TemporaryDirectory() as tmp:
            for section,key,value in changes:
                changed=copy.deepcopy(cfg); changed[section][key]=value
                path=Path(tmp)/'changed.json';write(path,changed,replace=True)
                with self.assertRaises(ValueError): config(path)

    def test_observation_radius_uses_actual_dw_free_volume(self):
        import math
        cfg=config(BASE/'configs/dw4_fuzzy_ddpg_v1.json')
        radius=1.1*(2*1.25*(.836/(math.pi**2/2))*math.log(100)/100)**.25
        result={'trace':[{'kind':'K','time':.001,'seq':1,'observation':[.2,.3,1.],
                          'action':9.,'statistics':[100,0,radius,0,100]}],
                'solutions':[{'time':.05,'seq':2,'cost':1.2}], 'time':.3,
                'valid':True,'B_calls':0,'K_calls':1,'NN_calls':1,
                'neighbor_cache_hits':0,'observation_seconds':.01}
        self.assertEqual(dw4.check_episode(result,cfg)['K_calls'],1)
        result['trace'][0]['statistics'][2]*=(.804/.836)**.25
        with self.assertRaises(RuntimeError):dw4.check_episode(result,cfg)

    def test_historical_training_scenes_keep_their_original_identity(self):
        for filename,name,volume in [('np4_fuzzy_ddpg_v1.json','defaultNarrowPassage4D',.804),
                                     ('np16_fuzzy_ddpg_v1.json','defaultNarrowPassage16D',.807),
                                     ('np8_fuzzy_ddpg_v2.json','defaultNarrowPassage8D',.807)]:
            cfg=config(BASE/'configs'/filename)
            self.assertEqual(cfg['scene']['name'],name)
            self.assertEqual(cfg['scene']['free_volume'],volume)
