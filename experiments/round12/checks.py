from apply12 import apply,np,pd
import unittest
class TrajectoryTests(unittest.TestCase):
    def run_pair(self,swap=False):
        t=np.arange(81)
        u=(t-40)*3.
        if swap:u=-np.abs(u)
        center=np.r_[u,-u]+500
        p=pd.DataFrame(dict(frame=np.tile(t,2),track_id=np.repeat([1,2],81),cls='player',x1=center-12,x2=center+12,y1=170,y2=230))
        x=np.zeros((162,518))
        x[:,6]=1
        g=np.tile(np.eye(2,3),(81,1,1))
        q,a=apply(p,x,g)
        self.assertFalse(q.duplicated(['frame','track_id']).any())
        self.assertEqual(len(a),int(swap))
        return q
    def test_swap(self):
        q=self.run_pair(True)
        self.assertEqual(q.track_id.iat[0],q.track_id.iat[-1])
    def test_no_swap(self):
        q=self.run_pair(False)
        self.assertTrue(q.track_id.equals(q.r11_id))
if __name__=='__main__':unittest.main()
