"""Shared ROS 2 topic index. An index is a topic-local record ID, not a view position."""

import math
from fractions import Fraction

import aslam_cv as acv
import numpy as np
import sm
from rclpy.serialization import deserialize_message
from rosbag2_py import ConverterOptions, SequentialReader, StorageFilter, StorageOptions
from rosidl_runtime_py.utilities import get_message

from .bag_storage import resolve_rosbag2_uri_and_storage_id


_NS = 1_000_000_000


def _number(value, option):
    # Interpret CLI decimals (e.g. 10e-9 seconds) before multiplying by 1e9.
    try:
        return Fraction(str(value))
    except (ValueError, ZeroDivisionError) as exc:
        raise RuntimeError(f"{option} must be a finite number, got {value!r}") from exc


class DatasetIterator:
    def __init__(self, dataset, indices=None):
        self.dataset = dataset
        self.indices = dataset.indices if indices is None else indices
        self.iter = iter(self.indices)

    def __iter__(self):
        return self

    def next(self):
        return next(self)


class BagDatasetReader:
    def __init__(self, bagfile, topic, bag_from_to, perform_synchronization):
        self.bagfile = bagfile
        self.topic = topic
        self.perform_synchronization = perform_synchronization
        if not topic:
            raise RuntimeError(f"A topic name is required for bag {bagfile}")

        uri, storage_id = resolve_rosbag2_uri_and_storage_id(bagfile)
        self.bag_reader = SequentialReader()
        self.bag_reader.open(StorageOptions(uri=uri, storage_id=storage_id),
                             ConverterOptions('cdr', 'cdr'))
        metadata = {m.name: m for m in self.bag_reader.get_all_topics_and_types()}
        if topic not in metadata:
            raise RuntimeError(f"Topic {topic} not found in {bagfile}")
        self.msg_type_str = metadata[topic].type
        if self.msg_type_str not in self._types:
            raise RuntimeError(f"Topic {topic} has type {self.msg_type_str}; "
                               f"expected {' or '.join(self._types)}")
        if metadata[topic].serialization_format != 'cdr':
            raise RuntimeError(f"Topic {topic} is not serialized as CDR")
        self.msg_type = get_message(self.msg_type_str)
        self.bag_reader.set_filter(StorageFilter(topics=[topic]))

        self.messages = []
        self._header_ns = []
        self.timestamp_corrector = sm.DoubleTimestampCorrector()
        while self.bag_reader.has_next():
            record = self.bag_reader.read_next()
            stamp = deserialize_message(record[1], self.msg_type).header.stamp
            ns = int(stamp.sec) * _NS + int(stamp.nanosec)
            self.messages.append(record)
            self._header_ns.append(ns)
            if perform_synchronization:
                # The corrector needs header/arrival pairs in acquisition order.
                self.timestamp_corrector.correctTimestamp(ns / _NS, record[2] / _NS)
        if not self.messages:
            raise RuntimeError(f"Topic {topic} in {bagfile} is empty")

        self.indices = self.sortByTime(range(len(self.messages)))
        stamps = self._header_ns
        zero = stamps.count(0)
        duplicate = sum(stamps[a] == stamps[b] for a, b in zip(self.indices, self.indices[1:]))
        backwards = sum(a > b for a, b in zip(stamps, stamps[1:]))
        if zero or duplicate or backwards:
            sm.logWarn(f"{topic}: header stamps in record order: {zero} zero, "
                       f"{duplicate} duplicate, {backwards} backwards; using header-time order")
        if bag_from_to is not None:
            self.indices = self.truncateIndicesFromTime(self.indices, bag_from_to)

    def sortByTime(self, indices):
        return sorted(indices, key=self._header_ns.__getitem__)

    def truncateIndicesFromTime(self, indices, bag_from_to):
        if len(bag_from_to) != 2:
            raise RuntimeError("bag_from_to requires a start and end time (seconds)")
        start, end = (_number(t, 'bag_from_to') * _NS for t in bag_from_to)
        if start >= end:
            raise RuntimeError("Bag start time must be less than end time")
        origin = min(self._header_ns)
        # A header is an integer ns. Round fractional bounds *inwards*.
        lo, hi = origin + math.ceil(start), origin + math.floor(end)
        kept = [i for i in indices if lo <= self._header_ns[i] <= hi]
        if not kept:
            raise RuntimeError(f"Topic {self.topic} has no messages in relative range {bag_from_to}")
        sm.logWarn(f"{self.topic}: kept {len(kept)} / {len(indices)} messages (from-to)")
        return kept

    def _time(self, idx):
        ns = self._header_ns[idx]
        if self.perform_synchronization:
            return acv.Time(self.timestamp_corrector.getLocalTime(ns / _NS))
        return acv.Time(*divmod(ns, _NS))

    def __iter__(self):
        return self.readDataset()

    def readDataset(self):
        return self._iterator(self, self.indices)

    def readDatasetShuffle(self):
        indices = self.indices.copy()
        np.random.shuffle(indices)
        return self._iterator(self, indices)
