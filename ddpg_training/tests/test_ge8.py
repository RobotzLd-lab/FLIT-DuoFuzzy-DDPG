"""The eight-dimensional registration cannot accept a GE4 model or changed geometry."""
import copy
from pathlib import Path
import tempfile
import unittest
from ddpg_training.src import evaluation
from ddpg_training.src.common import BASE, config, context_fields, write


class GE8Tests(unittest.TestCase):
    def test_eight_dimensional_native_snapshot_and_volume(self):
        cfg=config(BASE/'configs/ge8_fuzzy_ddpg_v1.json')
        scene=cfg['scene']
        self.assertEqual(scene['name'],'defaultGoalEnclosure8D')
        self.assertEqual(scene['dimensions'],8)
        self.assertEqual(scene['start'],[-.2]+[0]*7)
        self.assertEqual(scene['goal'],[.2]+[0]*7)
        self.assertEqual(scene['maxTime'],.5)
        self.assertAlmostEqual(scene['free_volume'],1-scene['goalOutsideWidth']**8+
            scene['goalInsideWidth']**8+(scene['goalOutsideWidth']-scene['goalInsideWidth'])/2*scene['goalGapWidth']**7)
        frozen=evaluation.freeze_benchmark(cfg)['source']['context'][scene['name']]
        for key in context_fields('GoalEnclosure'):self.assertEqual(frozen[key],scene[key])
        self.assertEqual(cfg['deployment']['inference_contract'],'fuzzy_ddpg_v2')
        self.assertTrue(cfg['fresh_initialization'])
        self.assertFalse(cfg['inherit_weights_or_replay'])

    def test_registered_geometry_and_interface_mismatch_are_rejected(self):
        cfg=config(BASE/'configs/ge8_fuzzy_ddpg_v1.json')
        with tempfile.TemporaryDirectory() as tmp:
            for section,key,value in [('scene','dimensions',4),('scene','goalGapWidth',.19),
                    ('scene','free_volume',.8),('scene','maxTime',.6),
                    ('deployment','inference_contract','fuzzy_ddpg_v1')]:
                bad=copy.deepcopy(cfg);bad[section][key]=value
                path=Path(tmp)/'bad.json';write(path,bad,replace=True)
                with self.assertRaises(ValueError):config(path)
