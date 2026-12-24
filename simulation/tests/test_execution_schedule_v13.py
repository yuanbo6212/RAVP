import unittest
import numpy as np

from ravp.dynamics_v2 import DynamicsConfig, make_prefix
from ravp.execution_schedule_v13 import episode
from ravp.planner_v2 import Config
from ravp.scenes_v2 import make_world


class ScheduleTests(unittest.TestCase):
    def test_short_prefix_covers_next_reserved_solver_interval(self):
        class Memory:
            def reset(self): pass
        class Stub:
            def __init__(self):
                self.w=make_world('easy',0)
                self.w.initial[2]=.5
                self.c=Config(episode_s=1.6)
                self.d=DynamicsConfig()
                self.memory=Memory()
            def reset_episode(self): pass
            def decide(self,method,t,state,mask,status):
                return make_prefix(state,[0.,0.],0.,.5,self.d),{'fallback':True}
        class Clock:
            def __init__(self): self.value=0.
            def __call__(self):
                self.value+=.09
                return self.value
        for delay, committed in ((0,4),(100,3),(200,2),(400,0)):
            with self.subTest(delay=delay):
                result=episode(Stub(),'compensated',delay,0,clock=Clock())
                applied=[d for d in result['decisions'] if d['execution_states'] is not None]
                self.assertTrue(applied)
                for d in applied:
                    self.assertEqual(d['committed_steps'],committed)
                    self.assertGreaterEqual(d['pending_coverage_steps'],d['reserved_steps'])
                    np.testing.assert_array_equal(d['execution_states'][0],d['release_state'])
                self.assertEqual(result['metrics']['end_time'],1.6)
                self.assertTrue(result['metrics']['mission_success'])


if __name__=='__main__': unittest.main()
