import unittest
import numpy as np
from reference.pilot.calibration.author_turn_pose import measure
from reference.pilot.calibration.score_curtain_opening import profile,holes

class ArtistCalibration(unittest.TestCase):
    def test_single_rigid_pose_and_leave_landmark_sensitivity(self):
        for keys in [(0,1,2,3,4),(0,1,3,4),(0,1,2,4)]:
            yaw,pitch,roll=measure(keys)['yawPitchRollDeg']
            self.assertTrue(21<yaw<29 and -6<pitch<1 and -6<roll<-1)
        with self.assertRaises(ValueError):measure((0,1,1,2))
    def test_true_air_is_not_the_color_of_an_eye_or_empty_observation(self):
        image=np.full((248,230,3),[178,180,182],float)
        with self.assertRaises(ValueError):holes(image)
        image[155:210,4:20]=[33,41,65];image[155:210,29:150]=[249,207,175]
        self.assertEqual(holes(image),{'rows':42,'backgroundAreaPx':9*42})
        image[155:210,20:29]=[31,39,65]
        self.assertEqual(holes(image)['backgroundAreaPx'],0)
    def test_two_bounded_skin_banks_required_for_side_lock(self):
        image=np.full((248,230,3),[170,174,183],float)
        image[151:206,14:81]=[250,207,175];image[151:206,81:113]=[36,36,75]
        with self.assertRaises(ValueError):profile(image)
        image[151:206,113:133]=[251,207,175]
        data=profile(image);self.assertEqual(data['faceToLockPx'],67);self.assertEqual(data['widthPx'],32)
