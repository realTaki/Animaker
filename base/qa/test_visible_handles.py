import unittest
import numpy as np
from PIL import Image
from base.fit.visible_handles import registered_box,read_box,tip_from_mask,edge_peaks,assign_visible

class VisibleHandles(unittest.TestCase):
    def test_registration_pins_baseline_to_candidate(self):
        raw=np.zeros((80,80,3),dtype='uint8');raw[8:62,20:60]=[140,85,165]
        base=Image.fromarray(raw)
        transform=registered_box(base,50,50,(25,4),(50,65))
        moved=Image.fromarray(np.roll(raw,5,axis=1))
        x=lambda im:np.mean(np.where(read_box(im,transform)[:,:,0]>100)[1])
        self.assertEqual(x(moved)-x(base),5)
        with self.assertRaises(ValueError):registered_box(base,0,100,(25,4),(50,65))
        with self.assertRaises(ValueError):registered_box(Image.new('RGB',(25,25)),25,25,(10,5),(20,20))
    def test_malformed_registration_and_visibility(self):
        im=Image.new('RGB',(80,80));anchor=(25,4);size=(50,65)
        for args,kw in [((anchor,size),{'contrast':-1}),((anchor,size),{'cross_fraction':2}),(((1,),size),{}),((anchor,(50.5,65)),{})]:
            with self.assertRaises(ValueError):registered_box(im,40,40,*args,**kw)
        for sample,size0 in [(np.ones((2,2,3)),1),(np.ones((2,2)),-1),(np.array([[np.nan]]),0)]:
            with self.assertRaises(ValueError):tip_from_mask(sample,size0)
    def test_visible_largest_component_only(self):
        m=np.zeros((30,40),bool);m[3:20,10:15]=True;m[26,33]=True
        self.assertEqual(tip_from_mask(m),[12,19])
        self.assertIsNone(tip_from_mask(m&~(np.indices(m.shape)[0]<20)))
    def test_exclusive_assignment_missing_and_untouchable(self):
        found=assign_visible([[10,8],[14,8],None, [30,7]],[(10,8,5),(30,7,3)],lambda x,y:x<23,scale=(6,6))
        self.assertEqual(set(found),{0})
        with self.assertRaises(ValueError):assign_visible([],[],lambda *_: True,scale=(0,2))
    def test_no_peak_across_missing_region(self):
        yy,xx=np.indices((35,36));m=(yy>=11)&((xx<13)|(xx>19))
        self.assertEqual(edge_peaks(m,(4,30)),[])
        with self.assertRaises(ValueError):edge_peaks(np.array([[0.,np.nan,1.],[1.,1.,1.]]),(0,2))
    def test_duplicates_and_forbidden_edges_never_win(self):
        tips=[[10,8],[10,8]];peaks=[(10,8,3),(10,8,7)]
        self.assertEqual(len(assign_visible(tips,peaks,lambda *_:True,scale=(5,8))),1)
        self.assertEqual(assign_visible(tips,peaks,lambda *_:False,scale=(5,8),reject=1e6),{})
        with self.assertRaises(ValueError):assign_visible(tips,peaks,lambda *_:True,scale=(5,8),reject=np.inf)
    def test_contour_extremum(self):
        yy,xx=np.indices((35,31));edge=8+np.maximum(0,12-np.abs(xx-14))
        peaks=edge_peaks(yy>=edge,(4,30),prominence=3)
        self.assertTrue(any(abs(x-14)<=1 and y>=18 for x,y,_ in peaks))

if __name__=='__main__':unittest.main()
