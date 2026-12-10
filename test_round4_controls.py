"""Regression checks for the sparse terrain input and exact opt-out paths."""
from pathlib import Path
import unittest

import numpy as np

from perception import PROBE_DISTANCES, SECTOR_ANGLES
from policy_runtime import simulator_type
from stride_control import ZERO as NO_STRIDE, wrapped_stride
from terrain_preview import INITIAL, ZERO, geometry, wrapped_preview


class RoundFourControls(unittest.TestCase):
    def test_bank_direction_and_invalid_measurements(self):
        scan=np.ones((19,5),dtype=np.float32)
        scan[:,:2]=4.
        self.assertEqual(geometry(scan),(0.,0.))
        for slope in (.10,-.10):
            scan[:,2:]=1.-slope*np.sin(SECTOR_ANGLES[:,None])*PROBE_DISTANCES[None,:]
            _,bank=geometry(scan)
            self.assertAlmostEqual(bank,slope-np.sign(slope)*.025,places=5)
        scan[9,0]=.5
        self.assertEqual(geometry(scan),(0.,0.))
        scan[:]=np.nan
        self.assertEqual(geometry(scan),(0.,0.))

    def test_zero_parameters_and_complete_outage(self):
        path=Path(__file__).resolve().parent/"runs/round3/release/gait.json"
        base=simulator_type(path)
        reference=base(policy_path=path)
        neutral=wrapped_preview(base,ZERO)(policy_path=path)
        blind=wrapped_preview(base,INITIAL)(policy_path=path)
        stride=wrapped_stride(base,NO_STRIDE)(policy_path=path)
        blind.depth_available=False
        for tick in range(75):
            command=(.43,.04,-.07) if tick<50 else (0.,0.,0.)
            for sim in (reference,neutral,blind,stride):
                sim.step(command)
        for sim in (neutral,blind,stride):
            np.testing.assert_array_equal(reference.data.qpos,sim.data.qpos)
            np.testing.assert_array_equal(reference.data.qvel,sim.data.qvel)
            np.testing.assert_array_equal(reference.last_action,sim.last_action)


if __name__=="__main__":
    unittest.main()
