# ROS2 imports
from rosbag2_py import SequentialReader, StorageOptions, ConverterOptions, StorageFilter
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
import os
import sm
import numpy as np
import pylab as pl
import aslam_cv as acv
from .bag_storage import resolve_rosbag2_uri_and_storage_id


def _stamp_to_ns(stamp):
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


class BagImuDatasetReaderIterator(object):
    def __init__(self,dataset,indices=None):
        self.dataset = dataset
        if indices is None:
            self.indices = np.arange(dataset.numMessages())
        else:
            self.indices = indices
        self.iter = self.indices.__iter__()
    def __iter__(self):
        return self
    def next(self):
        # required for python 2.x compatibility
        idx = next(self.iter)
        return self.dataset.getMessage(idx)
    def __next__(self):
        idx = next(self.iter)
        return self.dataset.getMessage(idx)

class BagImuDatasetReader(object):
    def __init__(self, bagfile, imutopic, bag_from_to=None, perform_synchronization=False):
        self.bagfile = bagfile
        self.topic = imutopic
        self.perform_synchronization = perform_synchronization

        if imutopic is None:
            raise RuntimeError("Please pass in a topic name referring to the imu stream in the bag file\n{0}".format(bagfile))

        # ROS2: Open bag using rosbag2_py (auto-detect sqlite3/mcap)
        bag_uri, storage_id = resolve_rosbag2_uri_and_storage_id(bagfile)
        storage_options = StorageOptions(uri=bag_uri, storage_id=storage_id)
        converter_options = ConverterOptions(
            input_serialization_format='cdr',
            output_serialization_format='cdr')

        bag_reader = SequentialReader()
        bag_reader.open(storage_options, converter_options)

        # Validate topic metadata before scanning
        topic_types = bag_reader.get_all_topics_and_types()
        msg_type_str = None
        for t in topic_types:
            if t.name == imutopic:
                if t.serialization_format and t.serialization_format != 'cdr':
                    raise RuntimeError(
                        "Unsupported serialization format '{}' for topic {} in {}.".format(
                            t.serialization_format, imutopic, bagfile))
                msg_type_str = t.type
                break

        if msg_type_str is None:
            raise RuntimeError("Could not find topic {0} in {1}.".format(imutopic, bagfile))
        if msg_type_str != "sensor_msgs/msg/Imu":
            raise RuntimeError(
                "Unsupported IMU Type: '{}'\nExpected: sensor_msgs/msg/Imu".format(msg_type_str))

        self.msg_type = get_message(msg_type_str)
        bag_reader.set_filter(StorageFilter(topics=[imutopic]))

        # Read filtered messages and build index
        self.messages = []
        self._header_ns = []

        while bag_reader.has_next():
            (topic, data, timestamp) = bag_reader.read_next()
            if topic == imutopic:
                msg = deserialize_message(data, self.msg_type)
                self.messages.append((topic, data, timestamp))
                self._header_ns.append(_stamp_to_ns(msg.header.stamp))

        if len(self.messages) == 0:
            raise RuntimeError("Could not find topic {0} in {1}.".format(imutopic, bagfile))

        self._check_timestamps()

        self.indices = list(range(len(self.messages)))

        # sort the indices by header.stamp (exact integer nanoseconds)
        self.indices = self.sortByTime(self.indices)

        # go through the bag and remove the indices outside the timespan [bag_start_time, bag_end_time]
        if bag_from_to:
            self.indices = self.truncateIndicesFromTime(self.indices, bag_from_to)

    def _check_timestamps(self):
        stamps = self._header_ns
        zero_count = sum(1 for t in stamps if t == 0)
        rev_count = sum(1 for a, b in zip(stamps, stamps[1:]) if b < a)
        dup_count = len(stamps) - len(set(stamps))
        if zero_count or rev_count or dup_count:
            sm.logWarn(
                "BagImuDatasetReader ({0}): timestamp anomalies detected "
                "(zero={1}, duplicate={2}, non-monotonic={3}).".format(
                    self.topic, zero_count, dup_count, rev_count))

    # sort the ros messages by the header time not message time
    def sortByTime(self, indices):
        self.timestamp_corrector = sm.DoubleTimestampCorrector()
        timestamps = list()

        for idx in indices:
            t_ns = self._header_ns[idx]
            timestamps.append(t_ns)

            if self.perform_synchronization:
                _, _, bag_timestamp = self.messages[idx]
                self.timestamp_corrector.correctTimestamp(
                    t_ns * 1e-9,
                    bag_timestamp * 1e-9
                )

        sorted_tuples = sorted(zip(timestamps, indices))
        sorted_indices = [tuple_value[1] for tuple_value in sorted_tuples]
        return sorted_indices

    def truncateIndicesFromTime(self, indices, bag_from_to):
        # some value checking
        if bag_from_to[0] >= bag_from_to[1]:
            raise RuntimeError("Bag start time must be smaller than end time.")

        if len(indices) == 0:
            return []

        timestamps_ns = [self._header_ns[idx] for idx in indices]
        bagstart_ns = min(timestamps_ns)
        baglength_s = (max(timestamps_ns) - bagstart_ns) * 1e-9

        if bag_from_to[0] < 0.0:
            sm.logWarn("Bag start time of {0} s is smaller 0".format(bag_from_to[0]))
        if bag_from_to[1] > baglength_s:
            sm.logWarn("Bag end time of {0} s is bigger than the total length of {1} s".format(bag_from_to[1], baglength_s))

        from_ns = bag_from_to[0] * 1e9
        to_ns = bag_from_to[1] * 1e9

        # find the valid timestamps while preserving original message indices
        valid_indices = []
        for idx, t_ns in zip(indices, timestamps_ns):
            rel_ns = t_ns - bagstart_ns
            if rel_ns >= from_ns and rel_ns <= to_ns:
                valid_indices.append(idx)

        sm.logWarn("BagImuDatasetReader: truncated {0} / {1} messages.".format(len(indices) - len(valid_indices), len(indices)))

        return valid_indices

    def __iter__(self):
        # Reset the bag reading
        return self.readDataset()

    def readDataset(self):
        return BagImuDatasetReaderIterator(self, list(self.indices))

    def readDatasetShuffle(self):
        indices = list(self.indices)
        np.random.shuffle(indices)
        return BagImuDatasetReaderIterator(self, indices)

    def numMessages(self):
        return len(self.indices)

    def getMessage(self, idx):
        topic, data, bag_timestamp = self.messages[idx]
        msg = deserialize_message(data, self.msg_type)

        if self.perform_synchronization:
            timestamp = acv.Time(self.timestamp_corrector.getLocalTime(
                _stamp_to_ns(msg.header.stamp) * 1e-9))
        else:
            timestamp = acv.Time(int(msg.header.stamp.sec), int(msg.header.stamp.nanosec))

        omega = np.array([msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z], dtype=np.float64)
        alpha = np.array([msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z], dtype=np.float64)
        if not (np.isfinite(omega).all() and np.isfinite(alpha).all()):
            raise ValueError("Non-finite IMU measurement at topic {} index {}".format(self.topic, idx))

        return (timestamp, omega, alpha)
