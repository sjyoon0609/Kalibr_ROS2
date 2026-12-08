import cv_bridge
import cv2
# ROS2 imports
from rosbag2_py import SequentialReader, StorageOptions, ConverterOptions, StorageFilter
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
import os
import numpy as np
import pylab as pl
import aslam_cv as acv
import sm
from .bag_storage import resolve_rosbag2_uri_and_storage_id


def _stamp_to_ns(stamp):
  return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def _decode_uncompressed_gray8(msg, cvb):
  bayer_codes = {
      "bayer_rggb8": cv2.COLOR_BAYER_BG2GRAY,
      "bayer_bggr8": cv2.COLOR_BAYER_RG2GRAY,
      "bayer_gbrg8": cv2.COLOR_BAYER_GR2GRAY,
      "bayer_grbg8": cv2.COLOR_BAYER_GB2GRAY,
  }
  layout = {
      "mono8": (1, None),
      "8UC1": (1, None),
      "mono16": (2, None),
      "16UC1": (2, None),
      "bgr8": (3, cv2.COLOR_BGR2GRAY),
      "8UC3": (3, cv2.COLOR_BGR2GRAY),
      "rgb8": (3, cv2.COLOR_RGB2GRAY),
      "bgra8": (4, cv2.COLOR_BGRA2GRAY),
      "8UC4": (4, cv2.COLOR_BGRA2GRAY),
      "rgba8": (4, cv2.COLOR_RGBA2GRAY),
  }

  enc = msg.encoding
  if enc in bayer_codes:
    bpp, cvt = 1, bayer_codes[enc]
  elif enc in layout:
    bpp, cvt = layout[enc]
  else:
    raise RuntimeError(
        "Unsupported Image Encoding: '{}'\nSupported are: "
        "16UC1 / mono16, 8UC1 / mono8, 8UC3 / rgb8 / bgr8, "
        "8UC4 / bgra8 / rgba8, "
        "bayer_rggb8, bayer_bggr8, bayer_gbrg8, bayer_grbg8".format(enc))

  h = int(msg.height)
  w = int(msg.width)
  step = int(msg.step)
  if h <= 0 or w <= 0 or step < w * bpp or len(msg.data) != step * h:
    raise RuntimeError(
        "Invalid Image buffer layout: {}x{}, step={}, data_len={}, bpp={}".format(
            w, h, step, len(msg.data), bpp))

  if step != w * bpp:
    rows = np.frombuffer(msg.data, dtype=np.uint8).reshape(h, step)
    packed = np.ascontiguousarray(rows[:, :w * bpp])
    if bpp == 2:
      dtype_16 = ">u2" if msg.is_bigendian else "<u2"
      im = packed.view(dtype_16).reshape(h, w).astype(np.uint16, copy=False)
    elif bpp == 1:
      im = packed.reshape(h, w)
    else:
      im = packed.reshape(h, w, bpp)
  else:
    im = np.asarray(cvb.imgmsg_to_cv2(msg, desired_encoding="passthrough"))

  if bpp == 2:
    im = (im // 256).astype(np.uint8)
  elif cvt is not None:
    im = cv2.cvtColor(im, cvt)

  if im.ndim != 2 or im.dtype != np.uint8:
    raise RuntimeError("Decoded image is not 2D uint8: shape={}, dtype={}".format(im.shape, im.dtype))
  return np.ascontiguousarray(im, dtype=np.uint8)


class BagImageDatasetReaderIterator(object):
  def __init__(self, dataset, indices=None):
    self.dataset = dataset
    if indices is None:
      self.indices = np.arange(dataset.numImages())
    else:
      self.indices = indices
    self.iter = self.indices.__iter__()

  def __iter__(self):
    return self

  def next(self):
    # required for python 2.x compatibility
    idx = next(self.iter)
    return self.dataset.getImage(idx)

  def __next__(self):
    idx = next(self.iter)
    return self.dataset.getImage(idx)


class BagImageDatasetReader(object):
  def __init__(self, bagfile, imagetopic, bag_from_to=None, perform_synchronization=False, bag_freq=None):
    self.bagfile = bagfile
    self.topic = imagetopic
    self.perform_synchronization = perform_synchronization
    self.uncompress = None

    if imagetopic is None:
      raise RuntimeError(
          "Please pass in a topic name referring to the image stream in the bag file\n{0}".format(bagfile))

    self.CVB = cv_bridge.CvBridge()

    # ROS2: Open bag using rosbag2_py (auto-detect sqlite3/mcap)
    bag_uri, storage_id = resolve_rosbag2_uri_and_storage_id(bagfile)
    storage_options = StorageOptions(uri=bag_uri, storage_id=storage_id)
    converter_options = ConverterOptions(
        input_serialization_format='cdr',
        output_serialization_format='cdr')

    self.bag_reader = SequentialReader()
    self.bag_reader.open(storage_options, converter_options)

    # Validate topic metadata before scanning
    topic_types = self.bag_reader.get_all_topics_and_types()
    self.msg_type_str = None
    for topic_metadata in topic_types:
      if topic_metadata.name == imagetopic:
        if topic_metadata.serialization_format and topic_metadata.serialization_format != 'cdr':
          raise RuntimeError(
              "Unsupported serialization format '{}' for topic {} in {}.".format(
                  topic_metadata.serialization_format, imagetopic, bagfile))
        self.msg_type_str = topic_metadata.type
        break

    if self.msg_type_str is None:
      raise RuntimeError("Could not find topic {0} in {1}.".format(imagetopic, bagfile))

    if self.msg_type_str not in ("sensor_msgs/msg/Image", "sensor_msgs/msg/CompressedImage"):
      raise RuntimeError(
          "Unsupported Image Type: '{}'\nSupported are: "
          "sensor_msgs/msg/CompressedImage, sensor_msgs/msg/Image".format(self.msg_type_str))

    self.msg_type = get_message(self.msg_type_str)
    self.bag_reader.set_filter(StorageFilter(topics=[imagetopic]))

    # Read filtered messages and build index
    self.messages = []
    self.index = []
    self._header_ns = []

    msg_idx = 0
    while self.bag_reader.has_next():
      (topic, data, timestamp) = self.bag_reader.read_next()
      if topic == imagetopic:
        msg = deserialize_message(data, self.msg_type)
        self.messages.append((topic, data, timestamp))
        self.index.append(msg_idx)
        self._header_ns.append(_stamp_to_ns(msg.header.stamp))
        msg_idx += 1

    if len(self.messages) == 0:
      raise RuntimeError("Could not find topic {0} in {1}.".format(imagetopic, bagfile))

    self._check_timestamps()

    self.indices = list(range(len(self.messages)))

    # sort the indices by header.stamp (exact integer nanoseconds)
    self.indices = self.sortByTime(self.indices)

    # go through the bag and remove the indices outside the timespan [bag_start_time, bag_end_time]
    if bag_from_to:
      self.indices = self.truncateIndicesFromTime(self.indices, bag_from_to)

    # go through and remove indices not at the correct frequency
    if bag_freq:
      self.indices = self.truncateIndicesFromFreq(self.indices, bag_freq)

  def _check_timestamps(self):
    stamps = self._header_ns
    zero_count = sum(1 for t in stamps if t == 0)
    rev_count = sum(1 for a, b in zip(stamps, stamps[1:]) if b < a)
    dup_count = len(stamps) - len(set(stamps))
    if zero_count or rev_count or dup_count:
      sm.logWarn(
          "BagImageDatasetReader ({0}): timestamp anomalies detected "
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
            bag_timestamp * 1e-9)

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
      sm.logWarn("Bag end time of {0} s is bigger than the total length of {1} s".format(
          bag_from_to[1], baglength_s))

    from_ns = bag_from_to[0] * 1e9
    to_ns = bag_from_to[1] * 1e9

    # find the valid timestamps while preserving original message indices
    valid_indices = []
    for idx, t_ns in zip(indices, timestamps_ns):
      rel_ns = t_ns - bagstart_ns
      if rel_ns >= from_ns and rel_ns <= to_ns:
        valid_indices.append(idx)
    sm.logWarn(
        "BagImageDatasetReader: truncated {0} / {1} images (from-to).".format(
            len(indices) - len(valid_indices), len(indices)))
    return valid_indices

  def truncateIndicesFromFreq(self, indices, freq):
    # some value checking
    if freq <= 0.0:
      raise RuntimeError("Frequency {0} Hz must be positive".format(freq))

    # find the valid timestamps using integer nanosecond deltas
    timestamp_last_ns = None
    valid_indices = []
    for idx in indices:
      t_ns = self._header_ns[idx]
      if timestamp_last_ns is None:
        timestamp_last_ns = t_ns
        valid_indices.append(idx)
        continue
      if (t_ns - timestamp_last_ns) * freq >= 1_000_000_000.0 - 1e-6:
        timestamp_last_ns = t_ns
        valid_indices.append(idx)
    sm.logWarn(
        "BagImageDatasetReader: truncated {0} / {1} images (frequency)".format(
            len(indices) - len(valid_indices), len(indices)))
    return valid_indices

  def __iter__(self):
    # Reset the bag reading
    return self.readDataset()

  def readDataset(self):
    return BagImageDatasetReaderIterator(self, list(self.indices))

  def readDatasetShuffle(self):
    indices = list(self.indices)
    np.random.shuffle(indices)
    return BagImageDatasetReaderIterator(self, indices)

  def numImages(self):
    return len(self.indices)

  def getImage(self, idx):
    topic, data, bag_timestamp = self.messages[idx]
    msg = deserialize_message(data, self.msg_type)

    if self.perform_synchronization:
      timestamp = acv.Time(self.timestamp_corrector.getLocalTime(
          _stamp_to_ns(msg.header.stamp) * 1e-9))
    else:
      timestamp = acv.Time(int(msg.header.stamp.sec),
                           int(msg.header.stamp.nanosec))

    # Detect message type from type string
    if self.msg_type_str == "sensor_msgs/msg/CompressedImage":
      if "compresseddepth" in msg.format.lower():
        raise RuntimeError("Unsupported CompressedImage format: '{}'".format(msg.format))
      im = self.CVB.compressed_imgmsg_to_cv2(msg, desired_encoding="passthrough")
      if im is None:
        raise RuntimeError("Failed to decode CompressedImage for topic {}".format(self.topic))
      img_data = np.asarray(im)
      if img_data.ndim == 3 and img_data.shape[2] == 3:
        img_data = cv2.cvtColor(img_data, cv2.COLOR_BGR2GRAY)
      elif img_data.ndim == 3 and img_data.shape[2] == 4:
        img_data = cv2.cvtColor(img_data, cv2.COLOR_BGRA2GRAY)
      if img_data.dtype == np.uint16:
        img_data = (img_data // 256).astype(np.uint8)
      if img_data.ndim != 2 or img_data.dtype != np.uint8:
        raise RuntimeError("Decoded CompressedImage is not 2D uint8: shape={}, dtype={}".format(
            img_data.shape, img_data.dtype))
      img_data = np.ascontiguousarray(img_data, dtype=np.uint8)
    elif self.msg_type_str == "sensor_msgs/msg/Image":
      img_data = _decode_uncompressed_gray8(msg, self.CVB)
    else:
      raise RuntimeError(
          "Unsupported Image Type: '{}'\nSupported are: "
          "sensor_msgs/msg/CompressedImage, sensor_msgs/msg/Image".format(self.msg_type_str))
    return (timestamp, img_data)
