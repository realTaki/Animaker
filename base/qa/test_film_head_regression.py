"""Regression guards for film-head inputs and actual exported topology.

Small model-free unit fixtures only; these are not Q2/e17 empirical results.
"""
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'fit'))
import film_head as fh
from face_openings import closed_curve, lens, on_ink, open_head, write_glb
from head_neck import before_collar, read_neck
from test_face_openings import egg, eye, MOUTH, H


class Crowns:
    first = 0
    turn = np.array([[0., -90.], [1., 0.]])
    crowns = [10, 50]
    masks = [np.pad(np.ones((70, 80), bool), ((10, 40), (20, 20))),
             np.pad(np.ones((70, 80), bool), ((50, 0), (20, 20)))]
    pictures = [np.zeros((120, 120, 3), np.uint8)] * 2

    def __len__(self):
        return 2

    def at(self, n):
        return n


class FilmInputGuards(unittest.TestCase):
    def test_chosen_front_uses_its_own_crown(self):
        notes = {'front': {'frame': 1, 'chin': 110}}
        fake = Crowns()
        class Table:
            yaw, axis, middle = np.array([-90., 0.]), 0., 0.
            def trusted(self):
                return np.ones(2, bool)
        with patch.object(fh, 'follow', return_value=None), patch.object(fh, 'Turntable', return_value=Table()) as table:
            yaw, sure, _ = fh.angles(notes, fake)
            self.assertEqual(table.call_args.args[2], 59.5)
        self.assertTrue(sure.all())
        self.assertEqual(yaw[1], 0)
        fake.masks = [m.copy() for m in fake.masks]
        fake.masks[1][68] = False
        with self.assertRaisesRegex(ValueError, 'front frame 1: no head mask at row 68'):
            fh.angles(notes, fake)

    def test_no_trusted_target_fallback(self):
        self.assertEqual(fh.nearest_frame([0., 45.], 0., [False, True]), 1)
        self.assertEqual(fh.nearest_frame([np.nan, 20., 360.], 0., [True, True, True]), 2)
        with self.assertRaisesRegex(ValueError, 'no trusted finite frame'):
            fh.nearest_frame([0., np.nan], 0., [False, True])

    def test_front_side_trust_and_explicit_rear_approximation(self):
        notes = {'front': {'frame': 0}, 'side': {'frame': 1}}
        fake = Crowns()
        self.assertEqual(len(fh.trusted_notes(notes, fake, [0., 90.], [False, True])), 1)
        self.assertEqual(fh.paint_frames(notes, fake, np.array([0.,90.,180.,270.]),
                                         np.array([True,True,False,True])), {0:0,90:1,180:2,270:3})
        with self.assertRaisesRegex(ValueError, 'no adequately aligned paint frame at 90'):
            fh.paint_frames(notes, fake, np.array([0.,90.,180.,270.]),
                            np.array([True,False,True,True]))

    def test_empty_held_support_is_not_zero_error(self):
        class Model:
            height = 100
            def mesh(self, *_): return (np.zeros((1, 1, 3)), None)
        self.assertIsNone(fh.outline_error(Model(), None, [], [], [], (.55, .84)))


class CollarGuards(unittest.TestCase):
    def test_single_step_never_resumes_below_collar(self):
        y = np.arange(100., 124.)
        half = np.r_[np.full(4, 10.), np.full(20, 14.)]
        e = np.stack([-half, half])
        kept = before_collar(e, y, 100)
        np.testing.assert_array_equal(y[kept[0]], y[:4])
        np.testing.assert_array_equal(kept[0], kept[1])

    def test_missing_rows_before_step_do_not_create_or_resume_evidence(self):
        y = np.arange(100., 108.)
        e = np.array([[np.nan, -10,-10,-14,-10,-10,np.nan,-10],
                      [np.nan, 10,10,14,10,10,np.nan,10]])
        np.testing.assert_array_equal(before_collar(e, y, 100)[0],
                                      [False,True,True,False,False,False,False,False])

    def test_pre_collar_frontal_width_and_empty_neck(self):
        m = np.zeros((124, 90), bool)
        m[:104, 35:55] = True
        m[104:, 31:59] = True
        neck, report = read_neck([m]*4, [0,90,180,270], [-45]*4,
                                 101.2, 120, 120, 100, collars=True)
        self.assertAlmostEqual(neck.q[2], 10., places=5)
        self.assertAlmostEqual(neck.q[4], 10., places=5)
        self.assertGreater(report['rows used'], 0)
        with self.assertRaisesRegex(ValueError, 'no usable frontal neck width'):
            read_neck([np.zeros_like(m)]*3, [0,90,-90], [-45]*3,
                      101.2, 120, 120, 100, collars=True)


class MouthTraceGuards(unittest.TestCase):
    def test_upper_edge_cannot_wrap_to_dark_bottom(self):
        rgb = np.full((60,120,3),220,np.uint8)
        rgb[-2:] = 20
        q = on_ink(rgb, np.array([[20.,1.],[99.,1.]]), 6)
        np.testing.assert_allclose(q[:,1],1.)

    def test_lower_edge_search_does_not_index_past_picture(self):
        rgb = np.full((60,120,3),220,np.uint8)
        q = on_ink(rgb,np.array([[20.,57.],[99.,57.]]),6)
        np.testing.assert_allclose(q[:,1],57.)
        rgb[58:60,20:100] = 20
        q = on_ink(rgb,np.array([[20.,57.],[99.,57.]]),6)
        self.assertTrue(np.isfinite(q).all() and q[:,1].min() >= 0 and q[:,1].max() <= 59)

    def test_invalid_and_degenerate_traces_are_named(self):
        rgb = np.full((60,120,3),220,np.uint8)
        coincident = np.array([[20.,30.],[20.,30.]])
        with self.assertRaisesRegex(ValueError, 'degenerate trace'):
            on_ink(rgb,coincident,6)
        with self.assertRaisesRegex(ValueError, 'degenerate trace'):
            lens(coincident,1.4,24)
        with self.assertRaisesRegex(ValueError,'trace outside'):
            on_ink(rgb,np.array([[20.,60.],[99.,60.]]),6)
        with self.assertRaisesRegex(ValueError,'degenerate trace'):
            closed_curve([[1,1],[1,1],[1,1]],36)


class ExportGuards(unittest.TestCase):
    def test_existing_positive_actual_export(self):
        parts, _ = open_head(egg(), H, {'eye.R': eye(-60), 'eye.L': eye(60)}, MOUTH,
                            np.full((440,400,3),230,np.uint8), -200)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'head.glb'
            write_glb(path,parts,H,0,Image.new('RGB',(8,8),'white'))
            each,together,errors,look_at=fh.export_gate(fh.read_glb(path))
        self.assertEqual((errors,look_at),([],[]))
        self.assertEqual({n:r['openEdges'] for n,r in each.items()},fh.EXPECTED_BOUNDARIES)
        self.assertEqual({n:r['boundaryCycles'] for n,r in each.items()},fh.EXPECTED_CYCLES)
        self.assertEqual(together['selfCrossings'],0)

    def test_negative_readback_counts_and_missing_parts(self):
        v = np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,-1.,0.],[0.,0.,1.]])
        f = np.array([[0,1,2],[0,1,3],[0,1,4],[0,0,1]])
        each,_,failures,_=fh.export_gate({'head':(v,f)})
        self.assertGreater(each['head']['zeroArea'],0)
        self.assertGreater(each['head']['overSharedEdges'],0)
        for text in ('zeroArea','overSharedEdges','openEdges','boundary cycles','expected parts'):
            self.assertTrue(any(text in message for message in failures),failures)
        _,_,failures,_=fh.export_gate({'head':(v,np.array([[0,1,999]]))})
        self.assertTrue(any('invalid positions/indices' in msg for msg in failures))

    def test_folds_and_crossings_are_warnings_on_a_usable_file(self):
        parts, _ = open_head(egg(), H, {'eye.R': eye(-60), 'eye.L': eye(60)}, MOUTH,
                            np.full((440,400,3),230,np.uint8), -200)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'head.glb'
            write_glb(path,parts,H,0,Image.new('RGB',(8,8),'white'))
            clean=fh.read_glb(path)
        name=next(n for n in clean if n.split('/')[0]=='head')
        v,f=clean[name]
        back=v[v[:,2].argmin()]                       # one point at the back of the head ...
        dented=np.where((v==back).all(1)[:,None],v*[1,1,-1.5],v)  # ... pushed out through the face
        each,together,failures,look_at=fh.export_gate({**clean,name:(dented,f)})
        self.assertEqual(failures,[])
        self.assertGreater(each['head']['selfCrossings'],0)
        self.assertTrue(any(m.startswith('head: ') and 'crossing triangle pairs; look at' in m for m in look_at),look_at)
        nothing={'folds':0,'selfCrossings':0}
        told=fh.worth_a_look({'head':{'folds':2,'selfCrossings':0},'eye.R':{'folds':1,'selfCrossings':0},'mouth':nothing},{'folds':3,'selfCrossings':3})
        self.assertEqual([m.split(';')[0] for m in told],['head: 2 sharp folds','eye.R: 1 sharp folds','between the parts: 3 crossing triangle pairs'])
        self.assertIn('look at this eye',told[1])

    def test_an_eye_moved_through_the_lid_is_found_between_the_parts(self):
        parts, _ = open_head(egg(), H, {'eye.R': eye(-60), 'eye.L': eye(60)}, MOUTH,
                            np.full((440,400,3),230,np.uint8), -200)
        parts['eye.R']={**parts['eye.R'],'points':parts['eye.R']['points']+[.1*H,0,0]}
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'head.glb'
            write_glb(path,parts,H,0,Image.new('RGB',(8,8),'white'))
            each,together,failures,look_at=fh.export_gate(fh.read_glb(path))
        self.assertEqual(failures,[])
        self.assertEqual([r['selfCrossings'] for r in each.values()],[0]*4)
        self.assertGreater(together['selfCrossings'],0)
        self.assertEqual([m.split(':')[0] for m in look_at],['between the parts'])

    def test_cli_accepts_a_file_with_warnings(self):
        with tempfile.TemporaryDirectory() as d:
            report={'export validation':'PASS','angle found for the front frame':0.,'export failures':[],
                    'export warnings':['head: 2 sharp folds; look at the jaw']}
            said=io.StringIO()
            with patch.object(sys,'argv',['film_head.py','build','notes.json',d]), \
                 patch.object(fh,'read_notes',return_value=({},None)), patch.object(fh,'check',return_value=[]), \
                 patch.object(fh,'build',return_value=(report,{})), patch.object(fh.shutil,'which',return_value=None), \
                 redirect_stdout(said):
                fh.main()
            self.assertIn('CHECK head: 2 sharp folds; look at the jaw',said.getvalue())
            self.assertIn('NEEDS_REVIEW: head.glb opens and can be edited',said.getvalue())
            self.assertEqual(json.loads((Path(d)/'report.json').read_text())['export warnings'],report['export warnings'])

    def test_cli_writes_rejected_report_and_nonzero_exit(self):
        with tempfile.TemporaryDirectory() as d:
            report = {'export validation':'FAIL','angle found for the front frame':0.,
                      'export failures':['head: zeroArea=1']}
            args=['film_head.py','build','notes.json',d]
            with patch.object(sys,'argv',args), patch.object(fh,'read_notes',return_value=({},None)),                  patch.object(fh,'check',return_value=[]), patch.object(fh,'build',return_value=(report,{})),                  redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    fh.main()
            self.assertEqual(error.exception.code,1)
            self.assertEqual(json.loads((Path(d)/'report.json').read_text())['export validation'],'FAIL')
            with patch.object(sys,'argv',args), patch.object(fh,'read_notes',side_effect=ValueError('bad film')):
                with self.assertRaisesRegex(ValueError,'bad film'):
                    fh.main()
            self.assertEqual(json.loads((Path(d)/'report.json').read_text())['export validation'],'NOT_BUILT')


if __name__ == '__main__':
    unittest.main()
