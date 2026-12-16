"""RR explicit geometry must remain tied to the trained map and native fields."""
import copy
from pathlib import Path
import tempfile
import unittest

from ddpg_training.src.common import BASE, config, context_fields, write
from ddpg_training.src.evaluation import freeze_benchmark
from ddpg_training.src.tables import linearized_actor

class RRTests(unittest.TestCase):
    def setUp(self):
        self.cfg=config(BASE/'runs/rr4_ddpg_v13/selected_config.json')

    def test_snapshot_preserves_actual_rectangles(self):
        scene=self.cfg['scene']
        native=freeze_benchmark(self.cfg)['source']['context'][scene['name']]
        for key in context_fields('RandomRectangles'):
            self.assertEqual(native[key],scene[key])
        self.assertEqual(len(native['fixedObstacles']),native['numObstacles'])
        self.assertEqual(scene['free_volume'],native['freeSpaceVolume'])
        self.assertEqual(scene['map_contract']['mode'],'fixed_explicit_geometry_v1')

    def test_geometry_and_interface_changes_are_rejected(self):
        variants=[]
        bad=copy.deepcopy(self.cfg);bad['scene']['fixedObstacles'][0]['center'][0]+=.001;variants.append(bad)
        bad=copy.deepcopy(self.cfg);bad['scene']['dimensions']=8;variants.append(bad)
        bad=copy.deepcopy(self.cfg);bad['scene']['numObstacles']-=1;variants.append(bad)
        bad=copy.deepcopy(self.cfg);bad['scene']['freeSpaceVolume']*=.99;variants.append(bad)
        bad=copy.deepcopy(self.cfg);bad['deployment']['inference_contract']='fuzzy_ddpg_v1';variants.append(bad)
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'bad.json'
            for variant in variants:
                write(p,variant,replace=p.exists())
                with self.assertRaises(ValueError):config(p)

    def test_export_linearization_preserves_nonconstant_actor(self):
        import torch
        from paper_training.agent import Actor
        torch.set_num_threads(1)
        with torch.random.fork_rng(),torch.no_grad():
            torch.manual_seed(20261116)
            for consequents in ([20,110,200],[1,8,15]):
                actor=Actor(consequents)
                actor.head[-1].weight.mul_(20)
                state=torch.cat((torch.rand(2048,9),torch.zeros(1,9),torch.ones(1,9)))
                direct=actor(state);fast=linearized_actor(actor)(state)
                self.assertGreater(float(direct.max()-direct.min()),.001)
                torch.testing.assert_close(direct,fast,rtol=2e-6,atol=4e-5)
