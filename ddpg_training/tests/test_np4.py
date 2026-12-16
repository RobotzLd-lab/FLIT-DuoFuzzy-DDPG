"""NP4 scene identity, native deployment and exact learning recovery checks."""
import copy
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from ddpg_training.src import evaluation, objective, np4
from ddpg_training.src.common import BASE, config, panels, write
from ddpg_training.src.training import agents_from, load_checkpoint, save_checkpoint


class NP4Tests(unittest.TestCase):
    def test_baseline_reuse_ignores_only_export_thread_count(self):
        cfg=config(BASE/'configs/np4_fuzzy_ddpg_v1.json')
        parallel=copy.deepcopy(cfg);parallel['deployment']['export_cpu_threads']=4
        self.assertTrue(np4.same_policy_specification(cfg,parallel))
        parallel['planner']['initialBatchSize']=50
        self.assertFalse(np4.same_policy_specification(cfg,parallel))
        parallel=copy.deepcopy(cfg);parallel['learning']['actor_lr']=.01
        self.assertFalse(np4.same_policy_specification(cfg,parallel))

    def test_incomplete_comparator_panel_ranks_without_imputing_a_gain(self):
        metrics={'FLIT':{'successes':32,'mean_J':3.,'final_cost_median':.6},
            'comparison':{'FIT':{'mean_time_reduction':None},'EIT':{'mean_time_reduction':None}}}
        original=copy.deepcopy(metrics)
        with tempfile.TemporaryDirectory() as tmp:
            write(Path(tmp)/'rank.json',{'rank':list(np4.rank(metrics))})
        self.assertEqual(metrics,original)
        valid=copy.deepcopy(metrics)
        for v in valid['comparison'].values(): v['mean_time_reduction']=-.5
        self.assertGreater(np4.rank(valid),np4.rank(metrics))

    def test_curve_summary_persists_unconditional_failed_runs(self):
        cfg=config(BASE/'configs/np4_fuzzy_ddpg_v1.json')
        metrics={'FLIT':{'successes':1,'mean_J':1.,'initial_cost_median':None,'final_cost_median':None,
            'runs':[{'events':[(.02,.8)]},{'events':[]}]}}
        summary=np4.curves(metrics,cfg)
        self.assertEqual(summary['FLIT']['cost_curve_samples'][-1]['successes'],1)
        self.assertIsNone(summary['FLIT']['cost_curve_samples'][-1]['median_cost'])
        with tempfile.TemporaryDirectory() as tmp:write(Path(tmp)/'curves.json',summary)

    def test_explicit_np4_scene_is_frozen_despite_daily_np8_demo(self):
        cfg=config(BASE/'configs/np4_fuzzy_ddpg_v1.json')
        frozen=evaluation.freeze_benchmark(cfg)
        self.assertEqual(frozen['source']['experiment']['context'],'defaultNarrowPassage4D')
        self.assertEqual(frozen['source']['context']['defaultNarrowPassage4D']['maxTime'],.35)
        self.assertEqual(frozen['planners']['default_FLITSTAR']['modelInterface'],'fuzzy_ddpg_v1')
        self.assertEqual(config()['scene']['dimensions'],8)

    def test_changed_scene_and_discount_cannot_pass_np4_config_check(self):
        cfg=config(BASE/'configs/np4_fuzzy_ddpg_v1.json')
        for section,key,value in [('scene','start',[-.3,0,0,0]),('scene','free_volume',.807),
                                  ('learning','discount_budget_seconds',.6)]:
            bad=copy.deepcopy(cfg);bad[section][key]=value
            with tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)/'bad.json';write(path,bad)
                with self.assertRaises(ValueError):config(path)

    def test_populated_checkpoint_and_next_gradient_are_recoverable(self):
        cfg=config(BASE/'configs/np4_fuzzy_ddpg_v1.json')
        cfg['learning']['replay_capacity_each']=128
        cfg['monitoring']['uniform_replay_max_samples']=64
        seeds=panels(cfg,739102)
        agents=agents_from(cfg,seeds)
        rng=np.random.default_rng(491)
        for k,a in agents.items():
            for _ in range(80):
                row={'action':float(rng.uniform(a.lo,a.hi)),'reward':float(rng.uniform(0,1)),
                    'done':bool(rng.random()<.1),'discount':.999,'dt':.01,'successful_followup':True}
                a.replay.add(a.state(rng.uniform(size=3)),row,a.state(rng.uniform(size=3)))
            a.update(129);a.carry=7;a.z=.12
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'ep.pt';save_checkpoint(path,129,agents,cfg,seeds)
            restored=agents_from(cfg,seeds);self.assertEqual(load_checkpoint(path,restored,cfg,seeds),129)
            for k in agents:
                a,b=agents[k],restored[k]
                np4.assert_checkpoint_equal(a.checkpoint(),b.checkpoint())
                before=a.checkpoint();np4.diagnostic_health(a)
                np4.assert_checkpoint_equal(before,a.checkpoint())
                self.assertEqual(a.action([.2,.3,.7],130),b.action([.2,.3,.7],130))
                np4.assert_checkpoint_equal(a.update(130),b.update(130))
                np4.assert_checkpoint_equal(a.checkpoint(),b.checkpoint())

    def test_np4_no_credit_before_first_real_B_and_terminal_no_bootstrap(self):
        cfg=config(BASE/'configs/np4_fuzzy_ddpg_v1.json')
        result={'trace':[{'kind':'K','time':.001,'seq':1,'observation':[.2,.3,1.], 'action':9.},
                         {'kind':'B','time':.1,'seq':3,'observation':[.2,.3,.5], 'action':110.}],
                'solutions':[{'time':.05,'seq':2,'cost':1.}], 'time':.35,
                'valid':True,'B_calls':1,'K_calls':1}
        rows=objective.transitions(result,cfg)
        self.assertEqual(len(rows['B']),1)
        self.assertTrue(rows['B'][0]['done'])
        self.assertGreater(rows['K'][0]['reward'],rows['B'][0]['reward'])
        self.assertAlmostEqual(rows['B'][0]['discount'],.99**(.25/.35))


if __name__=='__main__':unittest.main()
