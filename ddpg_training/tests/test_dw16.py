"""DW16 is a distinct frozen scene; historical deployments keep their identity."""
import copy
from pathlib import Path
import tempfile
import unittest

from ddpg_training.src import evaluation
from ddpg_training.src.common import BASE, config, context_fields, write


class DW16Tests(unittest.TestCase):
    def test_freeze_resolves_sixteen_dimensional_map_and_training_budget(self):
        cfg = config(BASE/'configs/dw16_fuzzy_ddpg_v1.json')
        frozen = evaluation.freeze_benchmark(cfg)
        scene = frozen['source']['context']['defaultDividingWalls16D']
        for key in context_fields('DividingWalls'):
            self.assertEqual(scene[key], cfg['scene'][key])
        self.assertEqual(len(scene['start']),16)
        self.assertEqual(scene['maxTime'],1.)
        self.assertAlmostEqual(cfg['scene']['free_volume'],
                              1-sum(scene['wallThicknesses'])*(1-sum(scene['gapWidths'])))
        self.assertEqual(cfg['learning']['critic_context'],['remaining_fraction','log_q_fraction'])
        self.assertTrue(cfg['fresh_initialization'])
        self.assertNotIn('continuation',cfg)

    def test_mismatched_map_dimension_volume_and_horizon_are_rejected(self):
        cfg = config(BASE/'configs/dw16_fuzzy_ddpg_v1.json')
        changes = [('scene','dimensions',4),('scene','free_volume',.807),
                   ('scene','start',[-.45,0,0,0]),('scene','numWalls',2),
                   ('scene','gapWidths',[.05,.03,.015,.015,.03,.05]),
                   ('scene','maxTime',1.2),('learning','discount_budget_seconds',.3)]
        with tempfile.TemporaryDirectory() as tmp:
            for section,key,value in changes:
                bad = copy.deepcopy(cfg)
                bad[section][key] = value
                path = Path(tmp)/'changed.json'
                write(path,bad,replace=True)
                with self.assertRaises(ValueError):
                    config(path)
