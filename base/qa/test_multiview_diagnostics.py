"""Role-free tests for registered masks, uncertainty, real depth and source wire overlays."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image
from multiview_diagnostics import analyze, run, load_views, sha, WIRE_COLOR


def emit_mask(path, m):
    Image.fromarray(m.astype(np.uint8)*255).save(path)


class MultiViewDiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.p = Path(self.tmp.name)
        self.source = np.zeros((100,100),bool); self.source[10:90,10:90] = True
        self.model = self.source.copy();self.model[70:80,82:90]=False;self.model[30:40,90:98]=True
        self.valid=np.ones((100,100),bool)
        self._make_files()
        self.manifest={'protocol':'multiview-diagnostics-v1','asset':{'path':'asset.bin','sha256':sha(self.p/'asset.bin')},
                       'registration_id':'frozen-qa','registration_note':'Same camera and scale fixture; no matching inferred here.',
                       'error_limit_px':8,'views':[self._view()]}
        self.man=self.p/'manifest.json'
    def tearDown(self):self.tmp.cleanup()
    def _make_files(self):
        (self.p/'asset.bin').write_bytes(b'fixture evidence');(self.p/'cage.json').write_text('{"fixture":"authored edges"}')
        for name,m in [('source_mask',self.source),('render_mask',self.model),('valid_mask',self.valid)]:emit_mask(self.p/(name+'.png'),m)
        for name,m,value in [('source_rgb',self.source,180),('render_rgb',self.model,210)]:
            a=np.zeros((100,100,3),np.uint8);a[m]=value;Image.fromarray(a).save(self.p/(name+'.png'))
    def _view(self):
        return dict(id='front',yaw_deg=0,split='fit',source_kind='observed',observation_note='Fixture known exact mask',camera_id='cam0',light_id='light0',light_split='fit',
                    **{k:k+'.png' for k in ['source_rgb','source_mask','valid_mask','render_rgb','render_mask']})
    def _save(self):self.man.write_text(json.dumps(self.manifest));return self.man
    def _bad(self):
        with self.assertRaises((ValueError,OSError,OverflowError)):run(self._save(),self.p/'bad-output')
        self.assertFalse((self.p/'bad-output').exists())
    def test_high_iou_still_two_signed_defect_crops(self):
        r=run(self._save(),self.p/'actual')
        c=r['views'][0]['comparison'];self.assertAlmostEqual(c['observable_iou'],6320/6480)
        self.assertEqual((c['source_only_px'],c['model_only_px']),(80,80))
        self.assertEqual((c['source_only_distance_px']['max_px'],c['model_only_distance_px']['max_px']),(5,8))
        self.assertEqual([x['region']['max_horizontal_run_px'] for x in r['inspection_crops']],[8,8])
        self.assertEqual({x['region']['kind'] for x in r['inspection_crops']},{'source_only','model_only'})
        self.assertEqual({tuple(x['region']['bbox_xyxy']) for x in r['inspection_crops']},{(82,70,90,80),(90,30,98,40)})
        self.assertEqual(r['board_sha256'],sha(self.p/'actual/diagnostic-board.jpg'))
    def test_brightness_not_geometry(self):
        emit_mask(self.p/'render_mask.png',self.source)
        # RGB files deliberately differ; only explicit mask geometry is scored.
        r,_=load_views(self._save());c=r['views'][0]['comparison']
        self.assertEqual((c['source_only_px'],c['model_only_px'],c['visible_enclosed_projected_gap_px']),(0,0,0))
        self.assertEqual(c['source_boundary_to_model_px']['max_px'],0)
    def test_unknown_and_enclosed_gap(self):
        a=np.zeros((30,30),bool);a[4:26,4:26]=True;b=a.copy();b[12:16,12:16]=False;v=np.ones_like(a)
        met,_=analyze(a,b,v);self.assertEqual(met['visible_enclosed_projected_gap_px'],16)
        v[12:16,12:16]=False;met,_=analyze(a,b,v);self.assertEqual(met['source_only_px'],0)
        self.assertEqual(met['visible_enclosed_projected_gap_px'],0)
        a=b.copy();met,_=analyze(a,b,np.ones_like(a));self.assertEqual(met['visible_enclosed_projected_gap_px'],0)
    def test_unobserved_and_separated_observable_regions(self):
        a=np.zeros((30,30),bool);b=a.copy();a[5:10,5:10]=True;b[5:10,20:25]=True;v=np.ones_like(a);v[:,14:17]=False
        met,_=analyze(a,b,v);self.assertEqual(met['source_only_distance_px']['unmeasured'],25);self.assertIsNone(met['source_only_distance_px']['max_px'])
        view=self.manifest['views'][0];view['source_kind']='unobserved';view['split']='diagnostic'
        for k in ['source_rgb','source_mask','valid_mask']: del view[k]
        r,_=load_views(self._save());self.assertIsNone(r['views'][0]['comparison'])
    def test_true_linear_depth_and_wire(self):
        d=np.full((100,100),np.nan,np.float32);d[self.model]=2.9;d[20,20]=2.82;d[25,25]=3.12;np.save(self.p/'depth.npy',d)
        wire=np.zeros_like(self.model);wire[20:80,40]=True;wire[40,20:80]=True;emit_mask(self.p/'wire.png',wire)
        self.manifest['depth']={'representation':'linear-camera-z-positive','units':'m','display_limits':[2.8,3.2]}
        self.manifest['wire_asset']={'path':'cage.json','sha256':sha(self.p/'cage.json'),'topology':'authored-polygon-edges'}
        self.manifest['views'][0].update(depth_npy='depth.npy',depth_capture_id='real' ,wire_mask='wire.png',wire_mode='visible',wire_capture_id='real_cage_cam0')
        r,items=load_views(self._save());m=r['views'][0]
        self.assertEqual(m['actual_depth']['foreground_px'],int(self.model.sum()))
        self.assertAlmostEqual(m['actual_depth']['min'],2.82,places=5)
        self.assertEqual(m['wire_on_observed_source_px'],119)
        self.assertEqual(np.array(items[0]['wire_overlay'])[40,40].tolist(),WIRE_COLOR.tolist())
        self.assertFalse(np.array_equal(np.array(items[0]['depth_img'])[20,20],np.array(items[0]['depth_img'])[25,25]))
        # Depth provenance guard; impossible true foreground NaN cannot pass.
        d[20,20]=np.nan;np.save(self.p/'depth.npy',d);self._bad()
    def test_depth_header_guard_before_allocation(self):
        v=self.manifest['views'][0];v.update(depth_npy='depth.npy',depth_capture_id='actual')
        self.manifest['depth']={'representation':'linear-camera-z-positive','units':'m','display_limits':[1,3]}
        # A tiny file cannot request an unbounded allocation via a false header.
        with (self.p/'depth.npy').open('wb') as f:
            np.lib.format.write_array_header_1_0(f,dict(descr='<f4',fortran_order=False,shape=(2**30,2**30)))
        self._bad()
        # Correct-shaped header but missing bytes also refuses before np.load.
        with (self.p/'depth.npy').open('wb') as f:
            np.lib.format.write_array_header_1_0(f,dict(descr='<f4',fortran_order=False,shape=(100,100)))
        self._bad()
    def test_nonbinary_and_mismatched_masks(self):
        Image.fromarray(np.full((100,100),127,np.uint8)).save(self.p/'source_mask.png');self._bad()
        emit_mask(self.p/'source_mask.png',np.ones((99,100),bool));self._bad()
    def test_alpha_is_not_silently_composited(self):
        img=Image.open(self.p/'render_rgb.png').convert('RGBA');img.save(self.p/'render_rgb.png')
        load_views(self._save()) # fully opaque RGBA is equivalent RGB
        img.putpixel((0,0),(10,20,30,254));img.save(self.p/'render_rgb.png');self._bad()
    def test_bad_asset_and_stale_directory(self):
        self.manifest['asset']['sha256']='0'*64;self._bad()
        self.manifest['asset']['sha256']=sha(self.p/'asset.bin');(self.p/'existing').mkdir();(self.p/'existing/sentinel').write_bytes(b'x')
        with self.assertRaises(ValueError):run(self._save(),self.p/'existing')
        self.assertEqual((self.p/'existing/sentinel').read_bytes(),b'x')
        r_ow=run(self._save(),self.p/'existing',overwrite=True)
        self.assertTrue((self.p/'existing'/'report.json').is_file())
        self.assertEqual(r_ow['protocol'],'multiview-diagnostics-v1')
    def test_held_out_angle_guard_and_light(self):
        held=copy.deepcopy(self.manifest['views'][0]);held.update(id='held',yaw_deg=15,split='heldout',light_split='heldout');self.manifest['views'].append(held)
        self.manifest['holdout_guard_deg']=10;self._bad() # Light reuse
        held['light_id']='other';held['yaw_deg']=8;self._bad()
        held['yaw_deg']=15;r,_=load_views(self._save());self.assertEqual([v['split'] for v in r['views']],['fit','heldout'])
    def test_reference_kind_and_no_warp(self):
        self.manifest['views'][0]['source_kind']='inferred';r,_=load_views(self._save());self.assertEqual(r['views'][0]['source_kind'],'inferred')
        self.manifest['views'][0]['source_kind']='unobserved';self._bad() # cannot use unknown source as zero mask
        self.manifest['views'][0]['source_kind']='observed';self.manifest['views'][0]['source_to_model_scale']=1.1;self._bad()
    def test_malformed_depth_wire_and_duplicate_ids(self):
        v=self.manifest['views'][0];v['wire_mode']='visible';self._bad();del v['wire_mode']
        v['depth_npy']='source_rgb.png';v['depth_capture_id']='RGB-fake';self.manifest['depth']={'representation':'linear-camera-z-positive','units':'m','display_limits':[1,3]};self._bad()
        del v['depth_npy'];del v['depth_capture_id'];del self.manifest['depth'];self.manifest['views'].append(copy.deepcopy(v));self._bad()

if __name__=='__main__':unittest.main()
