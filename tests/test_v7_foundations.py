"""Behavioral invariants: identity merges, semantic labels, fair full-frame GT."""
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
import pandas as pd
PROJECT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(PROJECT/'src'))
from cvfootball.offline_refinement import connect_tracklets
from cvfootball.ball_specialist import crop_labels,FourRoleEnsemble


def rows(tid,frames,role='player',scene=0,x=100):
    return [dict(frame=f,track_id=tid,cls=role,scene_id=scene,x1=x,y1=50,x2=x+20,y2=100) for f in frames]


class RefinementTests(unittest.TestCase):
    def connect(self,frame):
        features=np.tile(np.array([[1.,0.]],dtype=np.float32),(len(frame),1))
        return connect_tracklets(frame,np.arange(len(frame)),features,max_cosine_distance=.1,max_gap=10,spatial_factor=.2)
    def test_same_frame_cannot_merge_even_identical_appearance(self):
        frame=pd.DataFrame(rows(1,range(4))+rows(2,range(3,7)))
        out,log=self.connect(frame);self.assertFalse(log);self.assertEqual(out.track_id.nunique(),2)
    def test_role_scene_and_long_gap_block_links(self):
        for extra in [rows(2,range(4,8),role='referee'),rows(2,range(4,8),scene=1),rows(2,range(40,44))]:
            _,log=self.connect(pd.DataFrame(rows(1,range(4))+extra));self.assertFalse(log)
    def test_valid_link_preserves_every_detection_and_geometry(self):
        frame=pd.DataFrame(rows(1,range(4))+rows(2,range(4,8)))
        out,log=self.connect(frame)
        self.assertEqual(len(log),1);self.assertEqual(out.track_id.nunique(),1)
        pd.testing.assert_frame_equal(out.drop(columns=['track_id_raw']).drop(columns=['track_id']),frame.drop(columns=['track_id']))
        self.assertFalse(out.duplicated(['frame','track_id']).any())


class CropTests(unittest.TestCase):
    def test_ball_is_class_zero_with_correct_crop_coordinates(self):
        cls,cx,cy,w,h=map(float,crop_labels([[60,40,80,60]],(50,30,100,100)).split())
        self.assertEqual(cls,0);np.testing.assert_allclose([cx,cy,w,h],[.2,.2,.2,.2])
    def test_partial_ball_not_silently_labelled_as_whole(self):
        self.assertEqual(crop_labels([[45,40,65,60]],(50,30,100,100)),'')
    def test_full_frame_preserves_visible_edge_and_one_pixel_ball(self):
        lines=crop_labels([[-5,5,5,15],[10,10,11,11],[20,20,20,25]],(0,0,100,100),min_visible=0).splitlines()
        self.assertEqual(len(lines),2)
        np.testing.assert_allclose(list(map(float,lines[0].split()[1:])),[.025,.1,.05,.1])
    def test_ensemble_only_replaces_ball_not_people(self):
        import torch
        from ultralytics.engine.results import Results
        image=np.zeros((100,100,3),np.uint8)
        human=torch.tensor([[10,10,30,40,.9,0],[50,10,60,40,.8,1],[1,1,5,5,.7,3]])
        ball=torch.tensor([[20,20,24,24,.8,0]])
        class Fake:
            def __init__(self,boxes,names):self.boxes=boxes;self.names=names
            def predict(self,images,**kw):return [Results(image,path='a.jpg',names=self.names,boxes=self.boxes)]
        out=FourRoleEnsemble(Fake(human,FourRoleEnsemble.names),Fake(ball,{0:'ball'})).predict([image])[0]
        self.assertTrue(torch.equal(out.boxes.data[:2],human[:2]));self.assertEqual(out.boxes.cls.tolist(),[0,1,3])
        self.assertEqual(float(out.boxes.conf[-1]),float(ball[0,4]))


if __name__=='__main__':unittest.main()
