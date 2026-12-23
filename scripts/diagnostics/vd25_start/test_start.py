"""Synthetic failure cases, immutable input contracts and MuJoCo camera samples."""
import unittest
import cv2
import numpy as np
from study import BASE, OUT, POLICY, EXPECTED, read, digest, jobs, folder, other
import rollout
from entry import EntryGate
from arc import fragment, anchored, EarlySensor, RADIUS
from corridor import extend
from validation import fresh, attack, NAMES
from vd1_visual_front import intersect_pixels_with_plane


def good(i, **changes):
    row=dict(seq=i,generation=1,t=.30*i,valid=True,method="full",
             width_mm=.10,arc90=.70,arc50=.45,bias_mm=-3.,fit_mm=.26,
             pixel=.41,angle=.36,fraction=.98,rim_mm=74.)
    row.update(changes)
    return row


class GateTests(unittest.TestCase):
    def test_need_three_distinct_views(self):
        a=EntryGate()
        for i in (1,1,1,2):
            a.sample(good(i))
            for _ in range(15):
                self.assertEqual(a.advance(.02),0.)
        a.sample(good(3))
        self.assertTrue(a.accelerate)
        self.assertAlmostEqual(a.advance(.02),.042)
        for _ in range(80):
            self.assertLessEqual(a.advance(.02),.72)

    def test_partial_not_enough(self):
        a=EntryGate()
        for i in range(9):
            a.sample(good(i,method="anchored"))
            self.assertEqual(a.advance(.02),0.)
        a.sample(good(9))
        self.assertEqual(a.advance(.02),0.)
        a.sample(good(10))
        self.assertGreater(a.advance(.02),0.)
        self.assertEqual(a.want,0.)

    def test_partial_no_signed_trim(self):
        a=EntryGate()
        for i in range(7):
            a.sample(good(i,method="anchored" if i==3 else "full",bias_mm=4.))
        self.assertEqual(a.want,0.)
        self.assertGreater(a.target,0.)

    def test_weak_evidence(self):
        for change in (dict(rim_mm=49.),dict(pixel=1.8),dict(arc90=2.2),
                       dict(angle=2.1),dict(fraction=.78),dict(bias_mm=1.)):
            a=EntryGate()
            for i in range(3):a.sample(good(i,**(change if i==2 else {})))
            self.assertFalse(a.accelerate,change)
            self.assertLessEqual(a.target,.34,change)

    def test_withdrawal(self):
        for change in (dict(generation=3),dict(valid=False),dict(t=2.3),dict(seq=8),
                       dict(rim_mm=21.),dict(bias_mm=23.),dict(width_mm=np.inf),
                       dict(width_mm=1.26),dict(pixel=np.nan)):
            a=EntryGate()
            for i in range(4):
                a.sample(good(i))
                for _ in range(15):a.advance(.02)
            self.assertTrue(a.accelerate)
            old=a.gain
            a.sample(good(4,**change))
            self.assertEqual(a.target,0.)
            self.assertEqual(a.want,0.)
            self.assertLess(a.advance(.02),old)
            self.assertFalse(a.accelerate)

    def test_discontinuous_tick(self):
        a=EntryGate()
        for i in range(4):a.sample(good(i))
        self.assertGreater(a.advance(.02),0)
        self.assertEqual(a.advance(.05),0)
        self.assertFalse(a.accelerate)

    def test_signed_authority_unchanged(self):
        for z,b in ((64.,7.),(41.,-40.)):
            a=EntryGate()
            for i in range(20):
                a.sample(good(i,bias_mm=b,rim_mm=z))
                for _ in range(15):
                    v=a.advance(.02)
                    self.assertTrue(0<=v<=1)
                    self.assertLessEqual(abs(a.trim),.320001)
            self.assertAlmostEqual(a.trim,.32 if b>0 else -.24)


class CorridorTests(unittest.TestCase):
    """Rendered camera parameters, analytic stripe. No field imagery."""
    @classmethod
    def setUpClass(cls):
        cls.K=np.array([[252.23333,0.,311.235],[0.,250.70767,169.8947],[0.,0.,1.]])
        cls.T=np.array([[.00651959,-.02434965,.99968224,.44643878],
                        [-.99983166,-.01730499,.00609906,-.00569431],
                        [.01715098,-.99955372,-.02445837,-.00031663],[0.,0.,0.,1.]])
        cls.plane=np.array([.0543306969,-.014835895,.998412776,.55])
        y,x=np.indices((360,640))
        pts,valid=intersect_pixels_with_plane(np.column_stack((x.ravel(),y.ravel())),
                                               cls.K,cls.T,cls.plane)
        cls.xyz=pts.reshape(360,640,3)
        cls.roi=valid.reshape(360,640)&(cls.xyz[:,:,0]>=.35)&(cls.xyz[:,:,0]<=2.2)&(
            abs(cls.xyz[:,:,1])<=.8)&(y>=8)&(y<352)&(x>=8)&(x<632)
        cls.line=np.full((360,640),146,np.uint8)
        cv2.line(cls.line,(474,352),(488,255),27,7)

    def run_view(self,img,ref=(476.,8.)):
        return extend(self.roi,self.K,self.T,self.plane,ref,.80,img)

    def test_only_visible_far_side(self):
        original=self.roi.copy()
        u=self.run_view(self.line)
        delta=u&~original
        self.assertGreater(int(delta.sum()),50)
        np.testing.assert_array_equal(original,self.roi)
        np.testing.assert_array_equal(u[330:],original[330:])
        self.assertTrue(u[original].all())
        xyz=self.xyz[delta]
        self.assertTrue(((abs(xyz[:,1])>.80)&(abs(xyz[:,1])<=1.14)).all())
        self.assertTrue(((xyz[:,0]>=1.35)&(xyz[:,0]<=2.2)).all())

    def test_missing_or_ambiguous(self):
        for img in (np.zeros_like(self.line),np.full_like(self.line,180),np.full_like(self.line,30)):
            np.testing.assert_array_equal(self.run_view(img),self.roi)
        for s in (slice(330,352),slice(0,316),slice(298,319)):
            image=self.line.copy()
            image[s]=146
            np.testing.assert_array_equal(self.run_view(image),self.roi)
        image=self.line.copy()
        cv2.line(image,(458,352),(472,255),27,6)
        np.testing.assert_array_equal(self.run_view(image),self.roi)

    def test_wrong_reference(self):
        for ref in (None,(np.nan,3.),(476.,43.),(382.,8.),(100.,-8.),(461.,-38.)):
            np.testing.assert_array_equal(self.run_view(self.line,ref),self.roi)
        np.testing.assert_array_equal(self.run_view(self.line[:330]),self.roi)

    def test_no_original_image_changed(self):
        for name in ("blank","near_blank","adjacent","branch","brief"):
            src=np.repeat(self.line[:,:,None],3,axis=2)
            old=src.copy()
            b=attack(src,name,0,48)
            self.assertFalse(np.array_equal(b,src))
            np.testing.assert_array_equal(old,src)
            self.assertIs(attack(src,name,0,44),src)


class DepthTests(unittest.TestCase):
    def test_ambiguous(self):
        pic=np.full((190,400,3),88,np.uint8)
        pic[:22,117:173]=204
        mask,edge=fragment(pic)
        self.assertEqual(edge,21)
        pic[:20,253:314]=204
        with self.assertRaises(ValueError):fragment(pic)
        with self.assertRaises(ValueError):fragment(np.zeros_like(pic))

    def test_no_axis_solution_for_bad_depth(self):
        a=np.array([0.,.7,.71414284])
        for points in (np.zeros((308,3)),np.full((480,3),np.nan),np.ones((500,3))):
            with self.assertRaises((ValueError,np.linalg.LinAlgError)):
                anchored(points,a)

    def test_simulated_crop_and_timestamp(self):
        from rigid_audit import simulation
        sensor=EarlySensor(True)
        accepted=[]
        for label,m,g,im,z,truth in simulation():
            if label != "end":continue
            try: r=sensor.read(m,g,im,z)
            except ValueError:continue
            if r["method"]!="anchored":continue
            accepted.append(r)
            self.assertLess(abs(r["rim_mm"]-truth),4.)
            self.assertEqual(r["axis_source"],"encoder")
            for changes in (dict(depth_unit_m=.001),dict(depth_aligned_to_rgb=False),
                            dict(arm_encoder_timestamp=m["capture_timestamp"]-.09)):
                with self.assertRaises(ValueError):sensor.read(dict(m,**changes),g,im,z)
            with self.assertRaises(ValueError):sensor.read(m,g,im,np.zeros_like(z))
        self.assertTrue(accepted)


class PlanTests(unittest.TestCase):
    def test_frozen_actor(self):
        self.assertEqual(digest(POLICY/"policy.pt"),EXPECTED)
        p=read(POLICY/"model.json")
        self.assertTrue(p["simulation_only"])
        self.assertFalse(p["live_entry_available"])

    def test_unique_matched(self):
        keys=set()
        for suite,n in (("primary",100),("reserved",30),("fresh",60),("heldout",30),
                        ("duration",10),("geometry",30),("faults",8),("front",10),
                        ("legdelay",100),("rim",40),("hard",60),("transfer",120),
                        ("edges",80),("bias",20)):
            group=list(jobs("bend3",suite))
            self.assertEqual(len(group),n)
            for j in group:
                self.assertEqual(other(other(j,"trim2"),"bend3"),j)
                self.assertNotIn(folder(j),keys)
                keys.add(folder(j))

    def test_new_routes(self):
        v=[fresh(k,i) for k in NAMES for i in range(10)]
        self.assertEqual(len({s["seed"] for s in v}),60)
        self.assertTrue(all(.21<=s["curvature"]<=.50 for s in v))
        self.assertEqual(sum(s["road"]=="left" for s in v),30)
        self.assertEqual(set(s['lag_ms'] for s in v),{80,120,160})


class PredictionTests(unittest.TestCase):
    def test_standstill_and_bounds(self):
        import torch
        from lag_experiment import shifted, LEGS
        x = torch.zeros(1,79)
        x[:,0] = .2
        self.assertTrue(torch.equal(x,shifted(x,.01)))
        x[:,[34+i for i in LEGS]] = 30.
        before = x.clone()
        y = shifted(x,.01)
        self.assertTrue(torch.equal(before,x))
        self.assertLessEqual(float(torch.max(torch.abs(y-x))),.040001)
        self.assertEqual(int((x!=y).sum()),12)
        with self.assertRaises(ValueError):
            shifted(x,.025)

    def test_only_leg_outputs(self):
        import torch
        from lag_experiment import substitute, ARM, LEGS
        def mock(x,h):
            value = x.sum()
            return torch.ones(1,1,18)*value, h+value, value
        x = torch.zeros(1,79)
        x[:,0] = .15
        x[:,[34+i for i in LEGS]] = .05
        h = torch.ones(1,22)
        orig,hist,info = mock(x,h)
        y,s,k = substitute(mock,x,h,.006)
        self.assertTrue(torch.equal(s,hist) and torch.equal(info,k))
        self.assertTrue(torch.equal(orig[:,:,ARM],y[:,:,ARM]))
        self.assertTrue(torch.all(orig[:,:,LEGS]!=y[:,:,LEGS]))
        x[:,0] = 0.
        self.assertTrue(torch.equal(mock(x,h)[0],substitute(mock,x,h,.006)[0]))



class LowerRearTests(unittest.TestCase):
    def scene(self):
        mask=np.zeros((480,640),np.uint8)
        mask[8:472,312:332]=255
        mask[22:40,323:332]=0
        image=np.where(mask!=0,14,118).astype(np.uint8)
        return mask,dict(gray=image,raw_mask=mask.copy(),
                         depth_m=np.full(mask.shape,.544,dtype=np.float32),
                         allowed_pixels=np.ones(mask.shape,bool),blocked=np.zeros(mask.shape,bool))

    def test_keep_only_measured_near_pixels(self):
        from near_strip import lower
        mask,c=self.scene()
        before=mask.copy()
        log={}
        answer=lower(mask,c,log)
        np.testing.assert_array_equal(mask,before)
        self.assertIsNotNone(answer)
        self.assertEqual(log["step"],19)
        self.assertEqual(log["rows"],376)
        self.assertTrue(np.all(answer[:96]==0))
        np.testing.assert_array_equal(answer[96:],mask[96:])

    def test_reject_ambiguous_and_crossing_candidates(self):
        from near_strip import lower
        for rows,cols in ((slice(402,408),slice(32,530)),(slice(90,472),slice(359,377)),
                          (slice(168,210),slice(278,312)),(slice(2,23),slice(175,190))):
            mask,c=self.scene()
            mask[rows,cols]=255
            self.assertIsNone(lower(mask,c,{}))

    def test_do_not_rescue_gaps_or_missing_bottom(self):
        from near_strip import lower
        for lo,hi in ((0,44),(20,41),(175,198),(289,298),(433,480),(453,466),(471,472),(0,480)):
            mask,c=self.scene()
            mask[lo:hi]=0
            self.assertIsNone(lower(mask,c,{}))

    def test_reject_no_narrowing_or_nonlocal_thinning(self):
        from near_strip import lower
        for lo,hi in ((12,19),(22,39),(112,132),(376,397)):
            mask,c=self.scene()
            mask[8:472,312:332]=255
            mask[lo:hi,323:332]=0
            self.assertIsNone(lower(mask,c,{}))

    def test_reject_missing_color_mask_depth_and_roi(self):
        from near_strip import lower
        for channel,value in (("gray",118),("blocked",True),("depth_m",np.nan),("depth_m",0.0),
                               ("raw_mask",0),("allowed_pixels",False)):
            mask,c=self.scene()
            c[channel][322,:]=value
            self.assertIsNone(lower(mask,c,{}),channel)
        mask,c=self.scene()
        c.pop("raw_mask")
        self.assertIsNone(lower(mask,c,{}))
