import math
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from .render_rest_normals import check_camera,preflight


class SamePhysicalCamera(unittest.TestCase):
    def test_compares_the_signed_roll_not_just_eye_line_or_angle_label(self):
        def pose(z):
            s,c=math.sin(math.radians(z)),math.cos(math.radians(z))
            return {'world':[c,s,0,0,-s,c,0,0,0,0,1,0,2.19,1.35,4.48,1],
                    'projection':[1.,0,0,0,0,1.,0,0,0,0,1.,0,0,0,0,1.],
                    'size':[480,520]}
        check_camera(pose(-3.5),pose(-3.5+1e-8))
        with self.assertRaisesRegex(ValueError,'world'):check_camera(pose(-3.5),pose(+3.5))
        a=pose(-3.5);a['projection'][0]*=1.00001
        with self.assertRaisesRegex(ValueError,'projection'):check_camera(pose(-3.5),a)
        for dim in ([520,480],[],[-480,520]):
            with self.assertRaisesRegex(ValueError,'viewport'):check_camera(pose(-3.5),dict(pose(-3.5),size=dim))
        a=pose(-3.5);a['world'][0]=float('nan')
        with self.assertRaisesRegex(ValueError,'non-finite'):check_camera(a,pose(-3.5))


    def test_verified_capture_refuses_incomplete_or_stale_evidence(self):
        receipt={'size':[480,520],'world':[1.]*16,'projection':[1.]*16}
        with TemporaryDirectory() as tmp:
            d=Path(tmp)/'evidence'
            preflight(d,[0,26],{'0':receipt,'26':receipt})
            with self.assertRaisesRegex(ValueError,'yaw 26'):
                preflight(d,[0,26],{'0':receipt})
            self.assertFalse(d.exists())
            d.mkdir();(d/'0-0.png').write_bytes(b'untouched')
            with self.assertRaisesRegex(ValueError,'new or empty'):
                preflight(d,[0],{'0':receipt})
            self.assertEqual((d/'0-0.png').read_bytes(),b'untouched')
