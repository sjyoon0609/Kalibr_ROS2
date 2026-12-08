"""Run with the installed Humble overlay; set KALIBR_MEASURED_ROOT for EuRoC parity."""

import os
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
import unittest

import numpy as np

import aslam_cv as acv
import kalibr_common as kc
from kalibr_camera_calibration.CameraCalibrator import TargetDetector


class Frames:
    topic = '/test'

    def numImages(self):
        return 12

    def readDataset(self):
        for i in range(self.numImages()):
            yield i // 2, np.full((2, 4), i, dtype=np.int16)[:, ::2]


class Detector:
    def __init__(self, fail=None):
        self.parent = os.getpid()
        self.fail = fail

    def __reduce__(self):
        raise AssertionError("detector must not be pickled")

    def findTarget(self, image):
        assert os.getpid() != self.parent
        assert image.dtype == np.uint8 and image.flags.c_contiguous
        i = image[0, 0]
        if i == 6:
            if self.fail == 'exit':
                os._exit(7)
            if self.fail == 'exception':
                raise ValueError('frame 6 is corrupt')
            if self.fail == 'pickle':
                obs = Observation(i)
                obs.unpicklable = lambda: None
                return True, obs
        return i % 3 != 0, Observation(i)


class Observation:
    def __init__(self, frame):
        self.frame = frame

    def setTime(self, stamp):
        self.stamp = stamp


class ExtractionTest(unittest.TestCase):
    def extract(self, failure=None):
        return kc.extractCornersFromDataset(Frames(), Detector(failure), multithreading=True,
                                            numProcesses=2, clearImages=False)

    def test_stream_order_misses_and_duplicate_timestamps(self):
        self.assertEqual([(o.frame, o.stamp) for o in self.extract()],
                         [(i, i // 2) for i in range(12) if i % 3])

    def test_worker_exception_is_not_a_miss(self):
        with self.assertRaisesRegex(ValueError, 'frame 6 is corrupt'):
            self.extract('exception')

    def test_dead_worker_does_not_return_partial_detections(self):
        with self.assertRaises(BrokenProcessPool):
            self.extract('exit')

    def test_result_pickle_error_is_not_a_miss(self):
        with self.assertRaisesRegex(AttributeError, "pickle"):
            self.extract('pickle')

    def test_truncated_input_is_not_a_miss(self):
        ds = Frames()
        ds.readDataset = lambda: iter([(0, [[1]])])
        with self.assertRaisesRegex(RuntimeError, 'expected 12 frames, processed 1'):
            kc.extractCornersFromDataset(ds, Detector(), multithreading=True, numProcesses=2,
                                         clearImages=False)

    @unittest.skipUnless(os.environ.get('KALIBR_MEASURED_ROOT'), 'requires measured EuRoC bags')
    def test_measured_serial_parallel(self):
        root = Path(os.environ['KALIBR_MEASURED_ROOT'])
        # The repository's example contains EuRoC cam0 intrinsics. No separate
        # flight archive or successful prior calibration is needed for parity.
        config = (Path(__file__).resolve().parents[1] / 'src/aslam_offline_calibration'
                  / 'kalibr/config/camchain_example.yaml')
        chain = kc.CameraChainParameters(str(config))
        geometry = kc.AslamCamera.fromParameters(chain.getCameraParameters(0)).geometry
        # Cover the mono and IMU-camera call modes and both image-retention options.
        for name, no_pose in [('cam_april', True), ('imu_april', False)]:
            ds = kc.BagImageDatasetReader(str(root / 'bags' / name), '/cam0/image_raw')
            target = kc.CalibrationTargetParameters(str(root / name / 'april_6x6.yaml'))
            target_detector = TargetDetector(target, geometry)
            detector = target_detector.detector
            if not no_pose:  # Same corner outlier filter as IccCamera.
                detector_options = acv.GridDetectorOptions()
                detector_options.filterCornerOutliers = True
                detector = acv.GridDetector(geometry, target_detector.grid, detector_options)

            # Independent of the extraction wrapper: validate the accepted header
            # stamps, including which frames should legitimately be absent.
            find = detector.findTargetNoTransformation if no_pose else detector.findTarget
            expected = [t.toNSec() for t, image in ds.readDataset() if find(t, image)[0]]
            self.assertTrue(expected)
            for clear in (True, False):
                with self.subTest(bag=name, noTransformation=no_pose, clearImages=clear):
                    options = dict(noTransformation=no_pose, clearImages=clear)
                    serial = kc.extractCornersFromDataset(ds, detector, **options)
                    parallel = kc.extractCornersFromDataset(ds, detector, multithreading=True,
                                                            numProcesses=2, **options)
                    self.assertEqual(expected, [o.time().toNSec() for o in serial])
                    self.assertEqual(expected, [o.time().toNSec() for o in parallel])
                    if no_pose:
                        with self.assertRaisesRegex(RuntimeError, 'Extrinsics not set'):
                            parallel[0].getCornerReprojection(geometry)
                    else:
                        self.assertGreater(parallel[0].getCornerReprojection(geometry).size, 0)
                    for a, b in zip(serial, parallel):
                        np.testing.assert_array_equal(a.getCornersIdx(), b.getCornersIdx())
                        np.testing.assert_array_equal(a.getCornersImageFrame(), b.getCornersImageFrame())
                        np.testing.assert_array_equal(a.getCornersTargetFrame(), b.getCornersTargetFrame())
                        self.assertEqual((a.imRows(), a.imCols()), (b.imRows(), b.imCols()))
                        if not no_pose:
                            np.testing.assert_array_equal(a.T_t_c().T(), b.T_t_c().T())
                        if not clear:
                            np.testing.assert_array_equal(a.getImage(), b.getImage())
                        # The native archive also includes the pose-set flag, full
                        # double precision points, and the empty/nonempty cv::Mat.
                        self.assertTrue(a.__getstate__() == b.__getstate__())
                        if clear:
                            b.clearImage()
                            self.assertTrue(a.__getstate__() == b.__getstate__())


if __name__ == '__main__':
    unittest.main()
