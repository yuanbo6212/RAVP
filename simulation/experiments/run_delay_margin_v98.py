"""Compare shared segments selected by first discrimination and delay margin."""
from __future__ import annotations

from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.audit_gazebo_branch_evidence_v86 import world_from_metadata
from ravp.dynamics_v2 import DynamicsConfig
from ravp.execution_schedule_v13 import interval_dynamics, replay
from ravp.joint_trunk_v24 import first_status
from ravp.planner_v2 import Config, Tracking
from ravp.windows_v2 import safe_segments, visible


LAYOUTS = ('7655', '920100')
MODE_PAIRS = ((0, 2), (0, 1))
ARMS = ('earliest_discrimination', 'max_delay_margin')
TEMPLATES = ('window_lp_row_0', 'window_lp_row_1', 'dense_q24_row_0', 'dense_q24_row_1')
RELEASES = tuple(range(75, 84))
DECELERATIONS = (-.45, -.2, 0., .35, .65, .95, 1.25, 1.5)
YAW_OFFSETS = (0., -.45, .45, -.9, .9, -1.35, 1.35)
ROOT_TICK = 53
BASE_TRANSPORT_TICKS = 2
SEED = 981201
EVALUATION_DRAWS = 24


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write('\n')


def inputs(layout):
    folder = ROOT / 'results' / f'v92_matched_handoff_{layout}'
    return [folder / f'v92_held_{layout}' / 'fixture.json',
            *(folder / f'{name}.json' for name in TEMPLATES)]


def register(out):
    sources = ('ravp/execution_schedule_v13.py', 'ravp/windows_v2.py', 'ravp/joint_trunk_v24.py',
               'ravp/planner_v2.py', 'experiments/audit_gazebo_branch_evidence_v86.py')
    files = [Path(__file__), *(ROOT / path for path in sources),
             *(file for layout in LAYOUTS for file in inputs(layout))]
    write(out / 'registration.json', dict(
        schema='v98_common_segment_delay_margin',
        layouts=LAYOUTS, mode_pairs=MODE_PAIRS, candidate_decelerations=DECELERATIONS,
        candidate_yaw_offsets=YAW_OFFSETS, templates=TEMPLATES, release_ticks=RELEASES,
        root_tick=ROOT_TICK, base_transport_ticks=BASE_TRANSPORT_TICKS,
        eval_seed=SEED, eval_draws=EVALUATION_DRAWS,
        eval_perturbations=dict(actor_phase_ticks=(-.35, .35), vehicle_acceleration_scale=(.99, 1.01)),
        scope='Geometric closed loop. The sensor delivers target position tokens and missing detections. '
              'Both selectors have the same candidates, physical and tracking checks, '
              'transport buffer, and downstream scheduler. Rank on nominal predictions. Evaluate fresh '
              'paired rollouts on independently sampled actor phase and commanded acceleration response.',
        primary='All registered contexts and both simulated target motions. Probe the union of one tick '
                'below, at, and above both predicted margins, plus zero added delay. Report actual '
                'task completion, activation, ranking ties/reversals, and exact-clock agreement.',
        sha256={file.relative_to(ROOT).as_posix(): digest(file) for file in files},
    ))


def common_motion(nominal, last_tick, dt, deceleration, yaw_offset):
    """Keep the inherited translation, vary survey heading and waiting acceleration."""
    cut = len(nominal)-1
    speed = np.linalg.norm(nominal[cut, 2:4])
    direction = nominal[cut, 2:4] / speed
    brake = np.repeat(nominal[cut:cut+1], last_tick-cut, axis=0)
    velocities = np.clip(speed-np.arange(last_tick-cut+1)*dt*deceleration, 0., 2.95)
    brake[:, :2] += np.cumsum(.5*dt*(velocities[:-1]+velocities[1:]))[:, None]*direction
    brake[:, 2:4] = velocities[1:, None]*direction
    path = np.vstack((nominal, brake))
    # Reserve the original controls through the decision root. The survey
    # offset ramps, holds across the fork, and then returns to nominal yaw.
    ticks = np.arange(len(path))
    envelope = np.minimum(np.clip((ticks-ROOT_TICK)/15, 0., 1.), np.clip((83-ticks)/14, 0., 1.))
    aim = path[:, 4] + yaw_offset*envelope
    for k in range(ROOT_TICK+1, len(path)):
        path[k, 4] = path[k-1, 4] + np.clip(aim[k]-path[k-1, 4], -.10, .10)
    return path


class Case:
    def __init__(self, fixture, modes, actor_phase=0.):
        self.fixture = fixture
        self.modes = modes
        self.config = Config(**fixture['config'])
        self.dt = self.config.dt
        self.world = world_from_metadata(fixture['world'])
        self.times = self.dt*np.arange(round(self.config.episode_s/self.dt)+1)
        targets, blockers = self.world.predict(np.maximum(0., self.times+actor_phase*self.dt))
        self.targets = targets[:, modes].swapaxes(0, 1)
        self.blockers = blockers[:, modes].swapaxes(0, 1)
        self.static = self.world.static
        self.height = self.world.altitude
        self.half = self.world.bus_half
        self.dynamics = DynamicsConfig(dt=self.dt)
        self.clearance_margin = self.config.margin + (self.dynamics.amax+self.world.bus_amax)*self.dt**2/8

    def detects(self, path, stop=None):
        stop = len(self.times) if stop is None else stop
        return visible(path, self.targets[:, :stop], self.static, self.blockers[:, :stop], self.half,
                       altitude=self.height)

    def clearance(self, path, stop=None):
        stop = len(path) if stop is None else stop
        return safe_segments(path, self.blockers[:, :stop], self.static, self.half,
                             altitude=self.height, margin=self.clearance_margin)

    def motion(self, path):
        return [interval_dynamics(path[k:k+2], self.dt, self.dynamics)['valid']
                for k in range(len(path)-1)]

    def outcomes(self, path, motion_ok):
        detected = self.detects(path)
        clear = self.clearance(path)
        rows = []
        for index, seen in enumerate(detected):
            status = first_status(seen, self.times, Tracking(), self.config)
            terminal = bool(np.all(seen[-self.config.reid_frames:]))
            physical = bool(motion_ok and clear[index])
            rows.append(dict(status, terminal=terminal, physical=physical,
                             complete=bool(physical and terminal and not status['failed']
                                           and not status['terminal_unconfirmed'])))
        return rows

    def histories(self, path):
        # Target positions use the native geometric observation granularity.
        # Dynamic occupancy is modeled separately from this sensing channel.
        target_seen = self.detects(path)
        target = np.rint(self.targets[:, :, :2]/.25).astype(int)
        return [[tuple(target[i, k]) if target_seen[i, k] else None for k in range(len(path))]
                for i in range(len(self.modes))]


def templates_for(layout, dt):
    library = {}
    for name, path in zip(TEMPLATES, inputs(layout)[1:], strict=True):
        data = read(path)
        start = round(data['timestamps_s'][0]/dt)
        states = np.asarray(data['states'])
        for tick in RELEASES:
            library[(name, tick)] = states[tick-start:]
    return library


def process_response(path, rate, dt):
    """Integrate perturbed translational commands from the same initial state."""
    result = path.copy()
    times = dt*np.arange(len(path))
    inertial = path[0, :2]+times[:, None]*path[0, 2:4]
    result[:, :2] = inertial+rate*(path[:, :2]-inertial)
    result[:, 2:4] = path[0, 2:4]+rate*(path[:, 2:4]-path[0, 2:4])
    return result


def continuation(path, action, bank, dt):
    _, tick = action
    return np.vstack((path[:tick], replay(bank[action], path[tick], dt)))


def margin_policy(cover, fallback, history, prefix_ok, extra_delay):
    """Exact finite-tree margin and an executable policy for two scenarios."""
    assert len(history) == 2 and len(history[0]) == len(history[1])
    if history[0][:ROOT_TICK+1] != history[1][:ROOT_TICK+1]:
        raise ValueError('The registered root must have a common history')
    first = next((t for t in range(ROOT_TICK+1, len(history[0])) if history[0][t] != history[1][t]), None)
    common = frozenset((0, 1))
    groups = (((0,), (1,)) if first is not None else ())

    def eligible(group):
        return [action for action, covered in cover.items() if covered.issuperset(group)]

    def bound(group, at):
        if fallback.issuperset(group):
            return None  # Unbounded because no transport is needed.
        return max((action[1]-at-BASE_TRANSPORT_TICKS for action in eligible(group)), default=-10_000)

    shared = bound(common, ROOT_TICK)
    separated = -10_000
    split_bounds = []
    if first is not None and prefix_ok[first]:
        split_bounds = [bound(group, first) for group in groups]
        finite = [x for x in split_bounds if x is not None]
        separated = min(finite) if finite else None
    value = None if shared is None or separated is None else max(shared, separated)

    def scheduled(group, at):
        options = [a for a in eligible(group) if a[1] >= at+BASE_TRANSPORT_TICKS+extra_delay]
        return min(options, key=lambda a: (a[1], a[0])) if options else None

    shared_action = scheduled(common, ROOT_TICK)
    if shared_action is not None and not fallback.issuperset(common):
        policy = dict(kind='common', submit_tick=ROOT_TICK, actions=[shared_action]*2)
    elif not fallback.issuperset(common) and first is not None and prefix_ok[first]:
        policy = dict(kind='conditioned', submit_tick=first,
                      actions=[scheduled(group, first) for group in groups])
    else:
        policy = dict(kind='fallback', submit_tick=None, actions=[None, None])
    return value, first, shared, split_bounds, policy


def candidate(case, bank, deceleration, yaw_offset):
    nominal = np.asarray(case.fixture['native_common_states'])
    path = common_motion(nominal, len(case.times)-1, case.dt, deceleration, yaw_offset)
    motion = case.motion(path)
    prefix_ok = [all(motion[:k]) and bool(np.all(case.clearance(path[:k+1]))) for k in range(len(path))]
    history = case.histories(path)
    options = {}
    for action in bank:
        _, tick = action
        applied = continuation(path, action, bank, case.dt)
        valid = all(motion[:tick]) and all(case.motion(applied[tick:]))
        options[action] = frozenset(i for i, row in enumerate(case.outcomes(applied, valid)) if row['complete'])
    fallback = frozenset(i for i, row in enumerate(case.outcomes(path, all(motion))) if row['complete'])
    value, first, shared, individual, _ = margin_policy(options, fallback, history, prefix_ok, 0)
    cost = float(np.sum(np.diff(path[:, 2:4], axis=0)**2)+.1*np.sum(np.diff(path[:, 4])**2))
    return dict(deceleration=deceleration, yaw_offset=yaw_offset, B_ticks=value,
                first_discrimination_tick=first, common_bound_ticks=shared, individual_bound_ticks=individual,
                cost=cost, path=path, cover=options, fallback=fallback, histories=history, prefix_ok=prefix_ok)


def ranks(pool):
    def first(row):
        return np.inf if row['first_discrimination_tick'] is None else row['first_discrimination_tick']

    def bound(row):
        return np.inf if row['B_ticks'] is None else row['B_ticks']

    feasible = [k for k, row in enumerate(pool) if bound(row) >= 0]
    indices = feasible or range(len(pool))
    return dict(zip(ARMS, (
        min(indices, key=lambda k: (first(pool[k]), pool[k]['cost'], k)),
        min(indices, key=lambda k: (-bound(pool[k]), pool[k]['cost'], k)),
    ), strict=True))


def execute(nominal, realized, bank, choice, mode, extra_delay, rate):
    """Form each decision from delivered sensor codes on the flown shared path."""
    reference = choice['path']
    waiting = process_response(reference[ROOT_TICK:], rate, realized.dt)
    path = np.vstack((reference[:ROOT_TICK], waiting))
    observed = realized.histories(path)[mode]
    possible = frozenset((0, 1))
    action = None
    submitted = None
    for t in range(ROOT_TICK, RELEASES[-1]+1):
        if t > ROOT_TICK:
            matched = frozenset(i for i in possible if choice['histories'][i][t] == observed[t])
            # On a non-model token retain the previous compatibility set.
            possible = matched or possible
        if choice['fallback'].issuperset(possible):
            continue
        feasible = [a for a, seen in choice['cover'].items()
                    if seen.issuperset(possible) and a[1] >= t+BASE_TRANSPORT_TICKS+extra_delay]
        if feasible and choice['prefix_ok'][t]:
            action = min(feasible, key=lambda a: (a[1], a[0]))
            submitted = t
            break
    if action is not None:
        # The realization begins at the reached state. The selected command
        # carries only its frozen template and timestamp, regardless of truth.
        _, release = action
        anchored = replay(bank[action], path[release], realized.dt)
        shifted = process_response(anchored, rate, realized.dt)
        path = np.vstack((path[:release], shifted))
    score = realized.outcomes(path, all(realized.motion(path)))[mode]
    return dict(score, action=action, submitted_tick=submitted,
                receipt_tick=submitted+BASE_TRANSPORT_TICKS+extra_delay if submitted is not None else None,
                final_compatible_modes=sorted(nominal.modes[i] for i in possible))


def registered_ticks(selected):
    finite = [row['B_ticks'] for row in selected if row['B_ticks'] is not None and row['B_ticks'] >= 0]
    return sorted({0, *(bound+offset for bound in finite for offset in (-1, 0, 1) if bound+offset >= 0)})


def candidate_record(row, index):
    return dict(index=index, **{k: row[k] for k in ('deceleration', 'yaw_offset', 'B_ticks',
                'first_discrimination_tick', 'common_bound_ticks', 'individual_bound_ticks', 'cost')},
                options=[dict(template=key[0], tick=key[1], cover=sorted(value)) for key, value in row['cover'].items()],
                fallback=sorted(row['fallback']))


def forecast(out):
    lock = read(out / 'registration.json')
    assert all(digest(ROOT / file) == signature for file, signature in lock['sha256'].items())
    forecasts = []
    for layout, modes in product(LAYOUTS, MODE_PAIRS):
        fixture = read(inputs(layout)[0])
        case = Case(fixture, modes)
        bank = templates_for(layout, case.dt)
        began = perf_counter()
        pool = [candidate(case, bank, brake, yaw) for brake, yaw in product(DECELERATIONS, YAW_OFFSETS)]
        selected = ranks(pool)
        ticks = registered_ticks([pool[k] for k in selected.values()])
        timing_ms = (perf_counter()-began)*1e3
        for arm, index in selected.items():
            row = pool[index]
            prefix = dict(fixture, native_common_states=row['path'].tolist(), native_split_s=fixture['config']['episode_s'])
            write(out / 'prefixes' / f'{layout}_{modes[1]}_{arm}.json', prefix)
            for delay in ticks:
                _, _, _, _, policy = margin_policy(row['cover'], row['fallback'], row['histories'], row['prefix_ok'], delay)
                completed = [execute(case, case, bank, row, mode, delay, 1.)['complete'] for mode in range(2)]
                b = row['B_ticks']
                if all(completed) != (b is None or delay <= b):
                    raise AssertionError((layout, modes, arm, delay, b, completed, policy))
        forecasts.append(dict(layout=layout, modes=modes, index_by_arm=selected, extra_delay_ticks=ticks,
                              construction_wall_ms=timing_ms,
                              pool=[candidate_record(r, k) for k, r in enumerate(pool)]))
        print(layout, modes, [(arm, pool[k]['first_discrimination_tick'], pool[k]['B_ticks'],
                               pool[k]['deceleration'], pool[k]['yaw_offset']) for arm, k in selected.items()], flush=True)
    write(out / 'forecast.json', dict(registration_sha256=digest(out / 'registration.json'), blocks=forecasts))


def evaluate(out):
    lock = read(out / 'registration.json')
    assert all(digest(ROOT / file) == signature for file, signature in lock['sha256'].items())
    frozen = read(out / 'forecast.json')
    assert digest(out / 'registration.json') == frozen['registration_sha256']
    rng = np.random.default_rng(lock['eval_seed'])
    phase, rate = lock['eval_perturbations'].values()
    results = []
    for block in frozen['blocks']:
        layout, modes = block['layout'], block['modes']
        fixture = read(inputs(layout)[0])
        case = Case(fixture, modes)
        bank = templates_for(layout, case.dt)
        choices = {}
        for arm, index in block['index_by_arm'].items():
            row = block['pool'][index]
            choices[arm] = candidate(case, bank, row['deceleration'], row['yaw_offset'])
            assert candidate_record(choices[arm], index) == row
        for draw in range(lock['eval_draws']):
            actor_phase, response = rng.uniform(*phase), rng.uniform(*rate)
            realized = Case(fixture, modes, actor_phase)
            for delay, mode in product(block['extra_delay_ticks'], range(len(modes))):
                arms = {arm: execute(case, realized, bank, row, mode, delay, response) for arm, row in choices.items()}
                results.append(dict(layout=layout, modes=modes, draw=draw, mode=modes[mode],
                                    extra_delay_ticks=delay, actor_phase_ticks=actor_phase, acceleration_scale=response,
                                    arms=arms))
    write(out / 'rollouts.json', dict(forecast_sha256=digest(out / 'forecast.json'), rows=results))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('register', 'forecast', 'evaluate'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    dict(register=register, forecast=forecast, evaluate=evaluate)[args.action](args.out)
