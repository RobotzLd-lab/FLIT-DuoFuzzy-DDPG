"""The sixteen-dimensional registration cannot accept a GE4 model or changed geometry."""
import copy
from pathlib import Path
import tempfile
import unittest
from ddpg_training.src import evaluation
from ddpg_training.src.common import BASE, config, context_fields, write


class GE16Tests(unittest.TestCase):
    def test_sixteen_dimensional_native_snapshot_and_volume(self):
        cfg=config(BASE/'configs/ge16_fuzzy_ddpg_v1.json')
        scene=cfg['scene']
        self.assertEqual(scene['name'],'defaultGoalEnclosure16D')
        self.assertEqual(scene['dimensions'],16)
        self.assertEqual(scene['start'],[-.2]+[0]*15)
        self.assertIn(scene['goal'],([0]*16,[.05]+[0]*15))
        self.assertAlmostEqual(cfg['reward']['distance_lower_bound'], abs(scene['goal'][0]-scene['start'][0]))
        self.assertGreater(scene['maxTime'],0)
        self.assertAlmostEqual(scene['free_volume'],1-scene['goalOutsideWidth']**16+
            scene['goalInsideWidth']**16+(scene['goalOutsideWidth']-scene['goalInsideWidth'])/2*scene['goalGapWidth']**15)
        frozen=evaluation.freeze_benchmark(cfg)['source']['context'][scene['name']]
        for key in context_fields('GoalEnclosure'):self.assertEqual(frozen[key],scene[key])
        self.assertEqual(cfg['deployment']['inference_contract'],'fuzzy_ddpg_v2')
        self.assertTrue(cfg['fresh_initialization'])
        self.assertFalse(cfg['inherit_weights_or_replay'])

    def test_registered_geometry_and_interface_mismatch_are_rejected(self):
        cfg=config(BASE/'configs/ge16_fuzzy_ddpg_v1.json')
        with tempfile.TemporaryDirectory() as tmp:
            for section,key,value in [('scene','dimensions',4),('scene','goalGapWidth',.19),
                    ('scene','free_volume',.8),('scene','maxTime',.6),
                    ('scene','goal',[.2]+[0]*15),
                    ('deployment','inference_contract','fuzzy_ddpg_v1')]:
                bad=copy.deepcopy(cfg);bad[section][key]=value
                path=Path(tmp)/'bad.json';write(path,bad,replace=True)
                with self.assertRaises(ValueError):config(path)
