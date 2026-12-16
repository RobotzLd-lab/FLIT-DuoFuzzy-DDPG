"""Experiment identity, isolated random streams and atomic artifacts."""
import contextlib
import hashlib
import json
import os
from pathlib import Path
import random
import secrets
import subprocess

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'ddpg_training'
CONFIG = BASE / 'configs/np8_fuzzy_ddpg_v2.json'
BUILD = BASE / 'build'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda: f.read(1 << 20), b''):
            h.update(part)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value, replace=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not replace:
        raise FileExistsError(path)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, path)


def config(path=None):
    cfg = read(path or CONFIG)
    rr = cfg['version'] in ('rr4_fuzzy_ddpg_v1','rr8_fuzzy_ddpg_v1','rr16_fuzzy_ddpg_v1')
    np4 = cfg['version'] == 'np4_fuzzy_ddpg_v1'
    np16 = cfg['version'] == 'np16_fuzzy_ddpg_v1'
    dw4 = cfg['version'] in ('dw4_fuzzy_ddpg_v1','dw4_fuzzy_ddpg_v2')
    dw8 = cfg['version'] == 'dw8_fuzzy_ddpg_v1'
    dw16 = cfg['version'] == 'dw16_fuzzy_ddpg_v1'
    ge4v2 = cfg['version'] == 'ge4_fuzzy_ddpg_v2'
    ge8 = cfg['version'] == 'ge8_fuzzy_ddpg_v1'
    ge16 = cfg['version'] == 'ge16_fuzzy_ddpg_v1'
    optimized_ge = ge4v2 or ge8 or ge16
    ge4 = cfg['version'] in ('ge4_fuzzy_ddpg_v1','ge4_fuzzy_ddpg_v2')
    continuation = cfg['version'] in ('dw4_fuzzy_ddpg_v2','np8_fuzzy_ddpg_v3_6','np8_fuzzy_ddpg_v3_7','np8_fuzzy_ddpg_v3_8','np8_fuzzy_ddpg_v3_9')
    expected_reward='benchmark_trajectory_v4_first_solution' if rr or cfg['version'] in ('ge16_fuzzy_ddpg_v1','ge8_fuzzy_ddpg_v1','ge4_fuzzy_ddpg_v2','ge4_fuzzy_ddpg_v1','dw16_fuzzy_ddpg_v1','dw8_fuzzy_ddpg_v1','dw4_fuzzy_ddpg_v2','np8_fuzzy_ddpg_v3_8','np8_fuzzy_ddpg_v3_9') else 'benchmark_trajectory_v3'
    if ((not rr and cfg['version'] not in ('ge16_fuzzy_ddpg_v1','ge8_fuzzy_ddpg_v1','ge4_fuzzy_ddpg_v2','ge4_fuzzy_ddpg_v1','dw16_fuzzy_ddpg_v1','dw8_fuzzy_ddpg_v1','dw4_fuzzy_ddpg_v2','dw4_fuzzy_ddpg_v1','np16_fuzzy_ddpg_v1','np4_fuzzy_ddpg_v1','np8_fuzzy_ddpg_v3_5','np8_fuzzy_ddpg_v3_6','np8_fuzzy_ddpg_v3_7','np8_fuzzy_ddpg_v3_8','np8_fuzzy_ddpg_v3_9')) or cfg['reward']['version'] != expected_reward
            or cfg['algorithm'] != 'DDPG' or cfg['independent_controllers'] != ['B', 'K']
            or (not continuation and (not cfg['fresh_initialization'] or cfg['inherit_weights_or_replay']))
            or (continuation and (cfg['fresh_initialization'] or not cfg['inherit_weights_or_replay']))):
        raise ValueError('Unsupported or changed training specification')
    if cfg['scene']['maxTime'] != cfg['reward']['budget_seconds']:
        raise ValueError('Inconsistent horizon')
    expected_network={'conv_kernel_sizes':[3,5,7],'conv_channels_each':16,'conv_padding':'same',
        'branch_fusion':'elementwise_mean_after_relu','hidden_sizes':[64,128,128,64,32],
        'hidden_activation':'ReLU','actor_weights':'softmax','tsk_B':[20,110,200],'tsk_K':[3,9,15],
        'critic_action_fusion':'concat_normalized_action_after_state_encoder',
        'critic_hidden_activation':'LeakyReLU','critic_negative_slope':.01}
    if rr or cfg['version'] in ('np8_fuzzy_ddpg_v3_9','dw4_fuzzy_ddpg_v2','dw8_fuzzy_ddpg_v1','dw16_fuzzy_ddpg_v1','ge4_fuzzy_ddpg_v1','ge4_fuzzy_ddpg_v2','ge8_fuzzy_ddpg_v1','ge16_fuzzy_ddpg_v1'):
        expected_network['critic_action_fusion']='concat_normalized_action_and_training_context_after_state_encoder'
        if cfg['learning'].get('critic_context')!=['remaining_fraction','log_q_fraction']:
            raise ValueError('Unimplemented training Critic context')
    if rr or optimized_ge or cfg['version']=='np8_fuzzy_ddpg_v3_7' or (cfg['version'] in ('np8_fuzzy_ddpg_v3_8','np8_fuzzy_ddpg_v3_9') and
            cfg['deployment'].get('inference_contract')=='fuzzy_ddpg_v2'):
        expected_network['tsk_K']=[1,8,15]
        if cfg['deployment'].get('inference_contract')!='fuzzy_ddpg_v2':
            raise ValueError('Expanded actions require versioned v2 inference contract')
    if any(cfg['network'].get(k)!=v for k,v in expected_network.items()):
        raise ValueError('Network specification is not implemented by this runtime')
    expected_volume = (cfg['scene']['freeSpaceVolume'] if rr else read(BASE/'configs/ge16_geometry_v1.json')['scene']['free_volume'] if ge16 else
                       read(BASE/'configs/ge8_geometry_v1.json')['scene']['free_volume'] if ge8 else
                       read(BASE/'configs/ge4_geometry_v2.json')['scene']['free_volume'] if ge4v2 else
                       .99789375 if ge4 else .836 if dw4 or dw8 or dw16 else .804 if np4 else .807)
    if (cfg['features']['version']!=('lit_observation_v1' if np4 or np16 or dw4 or dw8 or dw16 or ge4 or ge8 or ge16 or rr else 'np8_observation_v1') or cfg['features']['q_log_floor']!=2 or
            cfg['planner']['rgg_eta']!=1.1 or cfg['scene']['free_volume']!=expected_volume or
            cfg['deployment']['bins_each_axis']!=201 or cfg['deployment']['dtype']!='float32' or
            cfg['deployment']['interpolation']!='trilinear' or cfg['learning']['actor_critic_update_ratio'] not in ('1:1','critic_warmup_then_1:1') or
            cfg['learning']['B_updates_per_new_transition']!=1 or cfg['learning']['warmup_episodes']!=128 or
            cfg['learning']['critic_weight_decay']!=0 or
            cfg['planner'].get('full_collision_check_order')!='midpoint63_then_remaining_full_grid'):
        raise ValueError('Configuration changes require an explicit runtime adaptation and new preflight')
    if np4:
        expected = dict(name='defaultNarrowPassage4D', type='NarrowPassage', objective='PathLength',
            goalType='GoalState', dimensions=4, boundarySideLengths=[1]*4,
            start=[-.2,0,0,0], goal=[.2,0,0,0], maxTime=.35,
            collisionCheckResolution=5e-6, wallThickness=.2, wallOffset=0,
            passageWidth=.02, passageOffset=.1, geometry_jitter=False, free_volume=.804)
        if cfg['scene'] != expected or cfg['learning']['discount_budget_seconds'] != .35:
            raise ValueError('NP4 geometry or discount horizon differs from registered specification')
        if cfg['deployment'].get('inference_contract') != 'fuzzy_ddpg_v1':
            raise ValueError('NP4 v1 requires its explicit inference contract')
    if np16:
        expected = dict(name='defaultNarrowPassage16D', type='NarrowPassage', objective='PathLength',
            goalType='GoalState', dimensions=16, boundarySideLengths=[1]*16,
            start=[-.2]+[0]*15, goal=[.2]+[0]*15, maxTime=1.,
            collisionCheckResolution=5e-6, wallThickness=.2, wallOffset=0,
            passageWidth=.035, passageOffset=.1, geometry_jitter=False, free_volume=.807)
        if cfg['scene'] != expected or cfg['learning']['discount_budget_seconds'] != 1.:
            raise ValueError('NP16 geometry or discount horizon differs from registered specification')
        if cfg['deployment'].get('inference_contract') != 'fuzzy_ddpg_v1':
            raise ValueError('NP16 v1 requires its explicit inference contract')
    if dw4:
        expected = dict(name='defaultDividingWalls4D', type='DividingWalls', objective='PathLength',
            goalType='GoalState', dimensions=4, boundarySideLengths=[1]*4,
            start=[-.45,0,0,0], goal=[.45,0,0,0], maxTime=.3,
            collisionCheckResolution=5e-6, numWalls=3, wallThicknesses=[.05,.1,.05],
            numGaps=6, gapWidths=[.05,.03,.01,.01,.03,.05],
            geometry_jitter=False, free_volume=.836)
        if cfg['scene'] != expected or cfg['learning']['discount_budget_seconds'] != .3:
            raise ValueError('DW4 geometry or discount horizon differs from registered specification')
        if cfg['deployment'].get('inference_contract') != 'fuzzy_ddpg_v1':
            raise ValueError('DW4 v1 requires its explicit inference contract')
    if dw8:
        expected = dict(name='defaultDividingWalls8D', type='DividingWalls', objective='PathLength',
            goalType='GoalState', dimensions=8, boundarySideLengths=[1]*8,
            start=[-.45]+[0]*7, goal=[.45]+[0]*7, maxTime=.6,
            collisionCheckResolution=5e-6, numWalls=3, wallThicknesses=[.05,.1,.05],
            numGaps=6, gapWidths=[.05,.03,.01,.01,.03,.05],
            geometry_jitter=False, free_volume=.836)
        if cfg['scene'] != expected or cfg['learning']['discount_budget_seconds'] != .6:
            raise ValueError('DW8 geometry or discount horizon differs from registered specification')
        if cfg['deployment'].get('inference_contract') != 'fuzzy_ddpg_v1':
            raise ValueError('DW8 v1 requires its explicit inference contract')
    if dw16:
        expected = dict(name='defaultDividingWalls16D', type='DividingWalls', objective='PathLength',
            goalType='GoalState', dimensions=16, boundarySideLengths=[1]*16,
            start=[-.45]+[0]*15, goal=[.45]+[0]*15, maxTime=1.,
            collisionCheckResolution=5e-6, numWalls=3, wallThicknesses=[.05,.1,.05],
            numGaps=6, gapWidths=[.05,.03,.01,.01,.03,.05],
            geometry_jitter=False, free_volume=.836)
        if cfg['scene'] != expected or cfg['learning']['discount_budget_seconds'] != 1.:
            raise ValueError('DW16 geometry or discount horizon differs from registered specification')
        if cfg['deployment'].get('inference_contract') != 'fuzzy_ddpg_v1':
            raise ValueError('DW16 v1 requires its explicit inference contract')
    if ge4 and not ge4v2:
        expected = dict(name='defaultGoalEnclosure4D', type='GoalEnclosure', objective='PathLength',
            goalType='GoalState', dimensions=4, boundarySideLengths=[1]*4,
            start=[-.2,0,0,0], goal=[.2,0,0,0], maxTime=.1,
            collisionCheckResolution=5e-6, goalOutsideWidth=.25, goalInsideWidth=.2,
            goalGapWidth=.2, geometry_jitter=False, free_volume=.99789375)
        if cfg['scene'] != expected or cfg['learning']['discount_budget_seconds'] != .1:
            raise ValueError('GE4 geometry or discount horizon differs from registered specification')
        if cfg['deployment'].get('inference_contract') != 'fuzzy_ddpg_v1':
            raise ValueError('GE4 v1 requires its explicit inference contract')
    if optimized_ge:
        registered = read(BASE/'configs'/('ge16_geometry_v1.json' if ge16 else 'ge8_geometry_v1.json' if ge8 else 'ge4_geometry_v2.json'))['scene']
        if cfg['scene'] != registered or cfg['learning']['discount_budget_seconds'] != registered['maxTime']:
            raise ValueError('Optimized GE differs from its frozen geometry registration')
        if cfg['deployment'].get('inference_contract') != 'fuzzy_ddpg_v2':
            raise ValueError('Optimized GE requires its explicit expanded-action interface')
        if cfg['learning'].get('reward_potential') != 'discounted_ideal_solved_time_v1':
            raise ValueError('Optimized GE requires its registered training reward potential')
        exploration = cfg['exploration']
        if exploration.get('warmup') != 'balanced_episode_constant_grid':
            raise ValueError('Optimized GE requires balanced episode exploration')
        actions = exploration['warmup_episode_actions']
        expected_pairs = [(b,k) for b in (20,50,110,200) for k in (1,3,8,15)]*8
        if sorted(zip(actions['B'],actions['K'])) != sorted(expected_pairs) or len(actions['B'])!=128 or len(actions['K'])!=128:
            raise ValueError('Optimized GE warmup must cover each B/K pair exactly eight times')
        if cfg['features']['gaussian_centers'] != [[0,.02,.05],[0,.05,.15],[0,.5,1]] or cfg['features']['gaussian_sigma'] != [[.02],[.06],[.25]]:
            raise ValueError('Optimized GE per-feature fuzzification differs from its specification')
    elif rr:
        import math
        scene = cfg['scene']
        if scene['type'] != 'RandomRectangles' or scene['dimensions'] not in (4,8,16):
            raise ValueError('Invalid RR scene')
        dimension = scene['dimensions']
        if (cfg['version'] != 'rr%d_fuzzy_ddpg_v1' % dimension or
                scene['name'] != 'defaultRandomRectangles%dD' % dimension or
                scene['boundarySideLengths'] != [1]*dimension or
                len(scene['start']) != dimension or len(scene['goal']) != dimension or
                scene['collisionCheckResolution'] != 5e-6 or
                scene['map_contract']['geometry_sha256'] != digest(scene['fixedObstacles'])):
            raise ValueError('RR geometry identity differs from its registration')
        for row in scene['fixedObstacles']:
            if (len(row['center']) != dimension or len(row['widths']) != dimension or
                    any(not math.isfinite(x) or abs(x) > .5 for x in row['center']) or
                    any(not math.isfinite(x) or not 0 < scene['minSideLength'] <= x <= scene['maxSideLength'] for x in row['widths'])):
                raise ValueError('Invalid RR rectangle')
        if (len(scene['fixedObstacles']) != scene['numObstacles'] or
                not 0 < scene['free_volume'] <= 1 or
                cfg['learning']['discount_budget_seconds'] != scene['maxTime'] or
                cfg['learning'].get('reward_potential') != 'discounted_ideal_solved_time_v1'):
            raise ValueError('Invalid fixed RR geometry or reward contract')
    elif cfg['learning'].get('reward_potential') is not None:
        raise ValueError('Reward potential requires its explicit training version')
    return cfg


def context_fields(scene_type):
    """Geometry fields owned by each supported native PDT context."""
    common=('type','goalType','dimensions','start','goal','boundarySideLengths',
            'maxTime','collisionCheckResolution')
    geometry={'NarrowPassage':('wallThickness','wallOffset','passageWidth','passageOffset'),
              'DividingWalls':('numWalls','wallThicknesses','numGaps','gapWidths'),
              'GoalEnclosure':('goalOutsideWidth','goalInsideWidth','goalGapWidth'),
              'RandomRectangles':('numObstacles','minSideLength','maxSideLength','fixedObstacles','freeSpaceVolume')}
    return common+geometry[scene_type]


def environment():
    env = dict(os.environ)
    env.pop('LD_PRELOAD', None)
    env.pop('PAPER_FLIT_PROFILE', None)
    env.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    cache=BUILD/'texcache'; cache.mkdir(parents=True,exist_ok=True)
    env.update(TEXMFCACHE=str(cache),TEXMFVAR=str(cache))
    env['LD_LIBRARY_PATH'] = '/opt/ros/noetic/lib:/opt/ros/noetic/lib/x86_64-linux-gnu:' + str(ROOT/'install/ompl/lib')
    return env


def identity():
    files = [CONFIG, BASE/'CMakeLists.txt', BASE/'run.sh', BASE/'__main__.py',
             ROOT/'paper_training/agent.py', ROOT/'paper_training/prepare.py',
             ROOT/'paper_training/cpp/observation.inc', ROOT/'paper_training/benchmark_deployment/run_benchmark.sh',
             ROOT/'install/ompl/lib/libompl.so.1.5.2']
    for folder, pattern in [('src','*.py'),('cpp','*'),('scripts','*.py'),('tests','*.py')]:
        files += sorted((BASE/folder).glob(pattern))
    files += [BUILD/'paper_training_worker', BUILD/'paper_benchmark', BUILD/'benchmark_report', BUILD/'paper_queue_check']
    files += sorted((BUILD/'generated/overlay').rglob('*.h'))
    files += sorted((BUILD/'generated/overlay').rglob('*.cpp'))
    files += [BUILD/'generated/paper_benchmark.cpp', BUILD/'generated/pdt_base_report.cpp', BUILD/'generated/overlay/upstream_hashes.json']
    files += sorted((BASE/'configs').glob('*.json'))
    files += [ROOT/'ompl/pdt/build-fuzzy/bin/benchmark', ROOT/'ompl/pdt/src/factories/src/learned_flit.cpp']
    files += sorted(p for p in (ROOT/'ompl/pdt/src/factories/learned_flit/core_v1').rglob('*') if p.is_file())
    return {str(p.relative_to(ROOT)): sha(p) for p in files if p.is_file()}


def panels(cfg, master=None):
    master = secrets.randbits(64) if master is None else master
    rng = random.Random(master)
    used = set()
    def draw(n):
        out = []
        while len(out) < n:
            s = rng.randrange(1, 2**32)
            if s not in used:
                used.add(s); out.append(s)
        return out
    streams = dict(zip(('init_B','init_K','explore_B','explore_K','replay_B','replay_K',
                        'monitor_B','monitor_K','evaluation_order'), draw(9)))
    return {'master': master, 'streams': streams,
            'training': draw(cfg['experiment']['training_episodes_max']),
            'development': draw(cfg['experiment']['development_seeds']),
            'test': draw(cfg['experiment']['independent_test_seeds']),
            'display': [draw(100) for _ in range(cfg['benchmark_target']['report_acceptance']['default_max_random_reports'])]}


@contextlib.contextmanager
def timing_lock():
    import fcntl
    path = ROOT/'ompl/pdt/build-fuzzy/.flit_benchmark.lock'
    with path.open('a') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Another training/benchmark process holds the shared timing lock')
        yield


def run_json(command, data=None, timeout=120):
    result = subprocess.run([str(v) for v in command], input=None if data is None else json.dumps(data, allow_nan=False),
                            text=True, capture_output=True, env=environment(), cwd=ROOT, timeout=timeout)
    if result.returncode:
        raise RuntimeError('Native command failed:\n' + result.stderr[-4000:] + result.stdout[-4000:])
    return json.loads(result.stdout)
