"""NP16 uses a registered training scene independently of editable demo maps."""
import copy
from pathlib import Path
import tempfile
import unittest

from ddpg_training.src import evaluation, np16
from ddpg_training.src.common import BASE, config, write


class NP16Tests(unittest.TestCase):
    def test_freeze_keeps_training_geometry_and_budget_outside_daily_defaults(self):
        cfg=config(BASE/'configs/np16_fuzzy_ddpg_v1.json')
        frozen=evaluation.freeze_benchmark(cfg)
        scene=frozen['source']['context']['defaultNarrowPassage16D']
        for key in ('dimensions','boundarySideLengths','start','goal','maxTime','passageWidth'):
            self.assertEqual(scene[key],cfg['scene'][key])
        self.assertEqual(frozen['source']['experiment']['context'],'defaultNarrowPassage16D')
        self.assertEqual(frozen['planners']['default_FLITSTAR']['modelInterface'],'fuzzy_ddpg_v1')
        self.assertEqual(len(scene['start']),16)

    def test_resume_cannot_silently_change_training_map_or_discount(self):
        cfg=config(BASE/'configs/np16_fuzzy_ddpg_v1.json')
        for section,key,value in [('scene','passageWidth',.04),('scene','free_volume',.804),
                                  ('learning','discount_budget_seconds',3.),('scene','start',[-.3]+[0]*15)]:
            changed=copy.deepcopy(cfg);changed[section][key]=value
            with tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)/'bad.json';write(path,changed)
                with self.assertRaises(ValueError):config(path)

    def test_episode_validation_uses_sixteen_dimensional_radius(self):
        cfg=config(BASE/'configs/np16_fuzzy_ddpg_v1.json')
        radius=1.0274369163965154
        result={'trace':[{'kind':'K','time':.001,'seq':1,'observation':[.2,.3,1.],
                          'action':9.,'statistics':[100,0,radius,0,100]}],
                'solutions':[{'time':.05,'seq':2,'cost':3.}], 'time':1.,
                'valid':True,'B_calls':0,'K_calls':1,'NN_calls':1,
                'neighbor_cache_hits':0,'observation_seconds':.01}
        self.assertEqual(np16.check_episode(result,cfg)['K_calls'],1)
        result['trace'][0]['statistics'][2]=.3545285834
        with self.assertRaises(RuntimeError):np16.check_episode(result,cfg)

    def test_historical_scene_specifications_remain_distinct(self):
        self.assertEqual(config(BASE/'configs/np4_fuzzy_ddpg_v1.json')['scene']['dimensions'],4)
        self.assertEqual(config()['scene']['dimensions'],8)
        self.assertEqual(config(BASE/'configs/np16_fuzzy_ddpg_v1.json')['features']['version'],'lit_observation_v1')
