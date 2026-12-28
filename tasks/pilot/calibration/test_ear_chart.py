"""Regression fixtures without character artwork or private captures."""
import unittest
import numpy as np
from PIL import Image,ImageDraw
from reference.pilot.calibration.measure_crown_scale import front_scale
from reference.pilot.calibration.fit_ear_chart import fit

class CalibrationTests(unittest.TestCase):
    def test_crown_to_chin_not_collar(self):
        a=Image.new('RGB',(120,140),'#c6c8ce')
        d=ImageDraw.Draw(a)
        d.ellipse((25,10,95,110),fill=(255,224,205))
        d.rectangle((54,109,66,111),fill=(87,47,42))
        d.rectangle((54,112,66,120),fill=(194,148,137))
        d.rectangle((44,121,76,136),fill=(22,20,31))
        m=front_scale(a,100)
        self.assertEqual((m['topY'],m['chinEdgeY'],m['roundedHeightPx']),(10,109.5,100))
    def test_chart_support(self):
        with self.assertRaises(ValueError):fit(np.zeros((502,492,3),dtype='uint8'))
        a=np.zeros((502,492,3),dtype='uint8')
        a[230:325,254:315]=[161,110,255]
        p=fit(a)
        self.assertEqual((len(p['paths']),len(p['regions'])),(7,2))
        np.testing.assert_allclose(p['paths'][0]['controls'][0],[.3678,-.1922],atol=.0001)
        a[242:275,274:312]=0
        with self.assertRaises(ValueError):fit(a)

if __name__=='__main__':unittest.main()
