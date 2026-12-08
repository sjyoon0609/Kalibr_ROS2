"""Run with /usr/bin/python3 after sourcing Humble and the Kalibr install overlay."""

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import rosbag2_py as rb
from rclpy.serialization import serialize_message
from sensor_msgs.msg import CompressedImage, Image, Imu

from kalibr_common import BagImageDatasetReader, BagImuDatasetReader


NS = 1_000_000_000
BASE = 1_700_000_000 * NS


def stamped(msg, ns):
    msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(ns, NS)
    return msg


def image(value=0, ns=BASE):
    return raw('mono8', 1, 1, 1, bytes([value]), ns=ns)


def raw(encoding, w, h, step, data, big=False, ns=BASE):
    msg = Image(encoding=encoding, width=w, height=h, step=step, is_bigendian=int(big))
    msg.data.frombytes(data)
    return stamped(msg, ns)


def imu(i, ns=BASE):
    msg = Imu()
    w, a = msg.angular_velocity, msg.linear_acceleration
    w.x, w.y, w.z = i + .25, -2.5, 3.75
    a.x, a.y, a.z = -4.25, 5.5, i - 9.75
    return stamped(msg, ns)


class ReaderTest(unittest.TestCase):
    def bag(self, topics, records, split=False):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        uri = Path(temp.name) / 'fixture'
        writer = rb.SequentialWriter()
        writer.open(rb.StorageOptions(uri=str(uri), storage_id='sqlite3',
                                      max_bagfile_duration=1 if split else 0),
                    rb.ConverterOptions('cdr', 'cdr'))
        for name, cls in topics.items():
            writer.create_topic(rb.TopicMetadata(name=name, type='sensor_msgs/msg/' + cls.__name__,
                                                 serialization_format='cdr'))
        # Record clock advances monotonically, independently of message headers.
        for i, (topic, msg) in enumerate(records):
            writer.write(topic, serialize_message(msg), BASE + (10 + 2 * i) * NS)
        del writer  # flush data and write metadata, including on early Humble versions
        return uri

    def test_order_range_repeat_shuffle_and_original_ids(self):
        records = []
        for i, offset in enumerate([30, 10, 20]):
            records.extend([('/photo', image(i, BASE + offset)),
                            ('/imu', imu(i, BASE + NS + offset))])
        bag = self.bag({'/photo': Image, '/imu': Imu}, records)
        for reader, topic, origin in [(BagImageDatasetReader, '/photo', BASE),
                                      (BagImuDatasetReader, '/imu', BASE + NS)]:
            with self.subTest(topic=topic):
                full = reader(bag, topic)
                self.assertEqual(full.indices, [1, 2, 0])
                ds = reader(bag, topic, bag_from_to=[0, 10e-9])
                self.assertEqual(ds.topic, topic)
                self.assertEqual(ds.indices, [1, 2])
                if topic == '/photo':
                    self.assertEqual(ds.numImages(), 2)
                    self.assertEqual(ds.getImage(0)[1].item(), 0)
                    payload_id = lambda sample: int(sample[1].item())
                else:
                    self.assertEqual(ds.numMessages(), 2)
                    stamp, omega, alpha = ds.getMessage(0)
                    self.assertEqual(stamp.toNSec(), origin + 30)
                    np.testing.assert_array_equal(omega, [.25, -2.5, 3.75])
                    np.testing.assert_array_equal(alpha, [-4.25, 5.5, -9.75])
                    self.assertEqual((omega.dtype, alpha.dtype), (np.float64, np.float64))
                    payload_id = lambda sample: int(sample[1][0] - .25)
                expected = [(origin + 10, 1), (origin + 20, 2)]

                def samples(it):
                    return [(s[0].toNSec(), payload_id(s)) for s in it]

                active = ds.readDataset()
                shuffled = ds.readDatasetShuffle()
                self.assertIsNot(shuffled.indices, ds.indices)
                self.assertCountEqual(samples(shuffled), expected)
                for it in (active, ds.readDataset(), ds):
                    self.assertEqual(samples(it), expected)

    def test_zero_duplicates_second_rollover_and_split_bag(self):
        times = [BASE + 1, 0, BASE - 1, BASE + 1]
        bag = self.bag({'/photo': Image}, [('/photo', image(i, t)) for i, t in enumerate(times)],
                       split=True)
        chunks = sorted(bag.glob('*.db3'))
        self.assertGreater(len(chunks), 1)
        for path in (bag, chunks[0]):
            ds = BagImageDatasetReader(path, '/photo')
            self.assertEqual([(t.toNSec(), im.item()) for t, im in ds],
                             [(0, 1), (BASE - 1, 2), (BASE + 1, 0), (BASE + 1, 3)])

    def test_sampling_after_range_uses_last_kept_header(self):
        # At 3 Hz, an interval of 333333333 ns is too short by 1/3 ns.
        offsets = [800_000_000, 0, 100_000_000, 433_333_333, 433_333_334, 600_000_000]
        bag = self.bag({'/photo': Image},
                       [('/photo', image(i, BASE + t)) for i, t in enumerate(offsets)])
        ds = BagImageDatasetReader(bag, '/photo', bag_from_to=[.1, .8], bag_freq=3)
        self.assertEqual(ds.indices, [2, 4, 0])
        self.assertEqual([im.item() for _, im in ds], [2, 4, 0])
        self.assertEqual(ds.truncateIndicesFromFreq([2, 4], 3), [2, 4])
        ds = BagImageDatasetReader(bag, '/photo', bag_from_to=[.1, .4333333339])
        self.assertEqual(ds.indices, [2, 3])
        ds = BagImageDatasetReader(bag, '/photo', bag_from_to=[.4333333331, .6])
        self.assertEqual(ds.indices, [4, 5])
        for freq in (0, -2, np.nan, np.inf):
            with self.subTest(freq=freq), self.assertRaisesRegex(RuntimeError, 'bag_freq'):
                BagImageDatasetReader(bag, '/photo', bag_freq=freq)
        for bounds in ([1, 0], [1, 1], [np.nan, 1], [2, 3]):
            with self.subTest(bounds=bounds), self.assertRaises(RuntimeError):
                BagImageDatasetReader(bag, '/photo', bag_from_to=bounds)

    def test_explicit_clock_synchronization(self):
        # Exact integral seconds are also exactly representable by the double corrector.
        bag = self.bag({'/imu': Imu}, [('/imu', imu(i, BASE + 2 * i * NS)) for i in range(3)])
        ds = BagImuDatasetReader(bag, '/imu', perform_synchronization=True)
        self.assertEqual([t.toNSec() for t, _, _ in ds], [BASE + (10 + 2*i)*NS for i in range(3)])

    def test_padded_raw_pixels_and_encodings(self):
        red_blue = [[76, 29], [29, 76]]
        cases = []
        for enc in ('mono8', '8UC1'):
            cases.append((raw(enc, 2, 2, 4, b'\x11\x12\xff\xfe\x21\x22\xff\xfe'),
                          [[17, 18], [33, 34]]))
        for enc in ('mono16', '16UC1'):
            for big in (False, True):
                pixels = np.array([[0x1234, 0xFE01], [0x00FF, 0x8002]],
                                  dtype='>u2' if big else '<u2')
                data = b''.join(row.tobytes() + b'\xaa' for row in pixels)
                cases.append((raw(enc, 2, 2, 5, data, big), [[18, 254], [0, 128]]))
        for enc in ('rgb8', 'bgr8', '8UC3', 'rgba8', 'bgra8', '8UC4'):
            red, blue = b'\xff\x00\x00', b'\x00\x00\xff'
            if enc in ('bgr8', '8UC3', 'bgra8', '8UC4'):
                red, blue = blue, red
            if enc in ('rgba8', 'bgra8', '8UC4'):
                red, blue = red + b'\x00', blue + b'\x77'
            data = red + blue + b'\xff' + blue + red + b'\xff'
            cases.append((raw(enc, 2, 2, len(data)//2, data), red_blue))
        # Pure red on a Bayer mosaic: red sites vary by the advertised phase.
        for phase, red_site in [('rggb', (0, 0)), ('bggr', (1, 1)),
                                ('gbrg', (1, 0)), ('grbg', (0, 1))]:
            rows = np.zeros((6, 7), np.uint8)
            y, x = red_site
            rows[y::2, x:6:2] = 255
            rows[:, -1] = 222  # pad
            cases.append((raw('bayer_' + phase + '8', 6, 6, 7, rows.tobytes()),
                          np.full((6, 6), 76)))
        bag = self.bag({'/photo': Image}, [('/photo', m) for m, _ in cases])
        ds = BagImageDatasetReader(bag, '/photo')
        self.assertEqual(ds.numImages(), len(cases))
        for (_, im), (msg, expected) in zip(ds, cases):
            with self.subTest(encoding=msg.encoding, endian=msg.is_bigendian):
                self.assertEqual(im.dtype, np.uint8)
                self.assertTrue(im.flags.c_contiguous)
                np.testing.assert_array_equal(im, expected)

    def test_compressed_png_and_jpeg(self):
        cases = []
        for ext, pixels, expected in [
                ('png', np.array([[[255, 0, 0, 250], [0, 0, 255, 1]]], np.uint8), [[29, 76]]),
                ('png', np.array([[0x00FF, 0xAB01]], np.uint16), [[0, 171]]),
                ('jpg', np.full((8, 8), 128, np.uint8), np.full((8, 8), 128))]:
            ok, encoded = cv2.imencode('.' + ext, pixels)
            self.assertTrue(ok)
            msg = CompressedImage(format=ext)
            msg.data.frombytes(encoded.tobytes())
            cases.append((msg, expected))
        bag = self.bag({'/photo': CompressedImage}, [('/photo', msg) for msg, _ in cases])
        ds = BagImageDatasetReader(bag, '/photo')
        self.assertEqual(ds.numImages(), len(cases))
        for (_, im), (_, expected) in zip(ds, cases):
            self.assertEqual(im.dtype, np.uint8)
            self.assertTrue(im.flags.c_contiguous)
            np.testing.assert_array_equal(im, expected)

    def test_topic_errors(self):
        bag = self.bag({'/photo': Image, '/imu': Imu, '/empty_image': Image, '/empty_imu': Imu},
                       [('/photo', image()), ('/imu', imu(0))])
        for reader, wrong, empty in [(BagImageDatasetReader, '/imu', '/empty_image'),
                                     (BagImuDatasetReader, '/photo', '/empty_imu')]:
            for topic, error in [(None, 'topic'), ('/missing', '/missing.*not found'),
                                 (wrong, wrong + '.*type'), (empty, empty + '.*empty')]:
                with self.subTest(reader=reader, topic=topic), self.assertRaisesRegex(RuntimeError, error):
                    reader(bag, topic)

    def test_bad_payload_errors_on_access(self):
        nan, inf = imu(0), imu(0)
        nan.angular_velocity.y, inf.linear_acceleration.z = float('nan'), float('inf')
        bad_png = CompressedImage(format='png')
        bad_png.data.frombytes(b'not a png')
        samples = {
            '/bad_imu': [nan, inf],
            '/bad_raw': [raw('32FC1', 1, 1, 4, bytes(4)), raw('rgb8', 2, 1, 5, bytes(5)),
                         raw('mono8', 2, 2, 2, bytes(3))],
            '/bad_compressed': [CompressedImage(format='png'), bad_png,
                                CompressedImage(format='16UC1; compressedDepth png')],
        }
        bag = self.bag({t: type(msgs[0]) for t, msgs in samples.items()},
                       [(t, m) for t, msgs in samples.items() for m in msgs])
        for topic, msgs in samples.items():
            getter = (BagImuDatasetReader(bag, topic).getMessage if topic == '/bad_imu'
                      else BagImageDatasetReader(bag, topic).getImage)
            for i in range(len(msgs)):
                with self.subTest(topic=topic, i=i), self.assertRaisesRegex(RuntimeError, rf'{topic}\[{i}\]'):
                    getter(i)


if __name__ == '__main__':
    unittest.main(verbosity=2)
