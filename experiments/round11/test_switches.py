from apply11 import *
import unittest

class SwitchTests(unittest.TestCase):
    def setUp(self):
        n=50
        f=np.arange(n)
        self.p=pd.DataFrame(dict(frame=np.r_[f,f],track_id=np.repeat([1,2],n),
            track_id_raw=np.repeat([1,2,3],[50,25,25]),conf=np.tile(np.where(f==25,.42,.85),2),
            x1=np.r_[f+100,150-f],y1=20,x2=np.r_[f+120,170-f],y2=80))
        self.x=np.zeros((100,518))
        self.x[np.arange(100),np.repeat([6,7,7,6],25)]=1
        self.g=np.tile(np.eye(2,3),(n,1,1))
    def test_crossing(self):
        q,c,_=apply(self.p,self.x,self.g)
        self.assertEqual(c.frame.tolist(),[25])
        self.assertNotEqual(q.track_id.iat[24],q.track_id.iat[25])
        self.assertFalse(q.duplicated(['frame','track_id']).any())
    def test_no_change(self):
        self.x[25:50]=self.x[0]
        q,c,_=apply(self.p,self.x,self.g)
        self.assertTrue(c.empty)
    def test_no_contact(self):
        self.p.loc[50:,['x1','x2']]+=200
        q,c,_=apply(self.p,self.x,self.g)
        self.assertTrue(c.empty)
    def test_bad_features(self):
        with self.assertRaises(ValueError):apply(self.p,self.x[1:],self.g)
if __name__=='__main__':unittest.main()
