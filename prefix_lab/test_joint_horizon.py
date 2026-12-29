import unittest
import numpy as np
from joint_horizon import align


class TestFutureCalls(unittest.TestCase):
    def setUp(self):
        self.y = np.array([0,-1,1,2,1,0,-1,2])
        self.ep = np.array([0]*4+[1]*4)
        self.user = self.ep+10
        self.fold = self.ep.copy()

    def test_replies_skipped_and_stop_at_episode_end(self):
        ix,target = align(self.y,self.ep,self.user,self.fold,3,(1,2,3))
        self.assertEqual(ix.tolist(),[0,2,3,4,5,7])
        self.assertEqual(target.tolist(),[[1,2,3],[2,3,3],[3,3,3],[0,2,3],[2,3,3],[3,3,3]])

    def test_reject_leakage(self):
        with self.assertRaises(ValueError):
            align(self.y,self.ep,np.zeros_like(self.ep),self.fold,3)
        with self.assertRaises(ValueError):
            align(self.y,self.ep,self.user,np.arange(len(self.ep)),3)
        with self.assertRaises(ValueError):
            align(self.y,np.array([0,1,0,0,1,1,1,1]),self.user,self.fold,3)

    def test_future_only_affects_target(self):
        a = self.y.copy()
        a[2] = 2
        ix,t = align(self.y,self.ep,self.user,self.fold,3)
        ix2,u = align(a,self.ep,self.user,self.fold,3)
        self.assertEqual(self.y[ix[0]],a[ix2[0]])
        self.assertNotEqual(t[0,0],u[0,0])
        self.assertTrue(np.array_equal(t[1:],u[1:]))
