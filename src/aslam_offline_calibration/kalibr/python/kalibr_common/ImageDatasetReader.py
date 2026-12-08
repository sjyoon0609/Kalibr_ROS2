import math

import cv2
import cv_bridge
import numpy as np
import sm
from rclpy.serialization import deserialize_message

from ._bag_dataset import BagDatasetReader, DatasetIterator, _NS, _number


# Number of channels and, where needed, the conversion to grayscale.
_LAYOUT = {
    'mono8': (1, None), '8UC1': (1, None),
    'mono16': (1, None), '16UC1': (1, None),
    'rgb8': (3, cv2.COLOR_RGB2GRAY), 'bgr8': (3, cv2.COLOR_BGR2GRAY),
    '8UC3': (3, cv2.COLOR_BGR2GRAY), 'rgba8': (4, cv2.COLOR_RGBA2GRAY),
    'bgra8': (4, cv2.COLOR_BGRA2GRAY), '8UC4': (4, cv2.COLOR_BGRA2GRAY),
    'bayer_rggb8': (1, cv2.COLOR_BAYER_BG2GRAY),
    'bayer_bggr8': (1, cv2.COLOR_BAYER_RG2GRAY),
    'bayer_gbrg8': (1, cv2.COLOR_BAYER_GR2GRAY),
    'bayer_grbg8': (1, cv2.COLOR_BAYER_GB2GRAY),
}


def _raw_gray(msg):
    if msg.encoding not in _LAYOUT:
        raise ValueError(f"unsupported image encoding {msg.encoding!r}")
    channels, conversion = _LAYOUT[msg.encoding]
    dtype = np.dtype('uint8')
    if msg.encoding in ('mono16', '16UC1'):
        dtype = np.dtype('>u2' if msg.is_bigendian else '<u2')
    h, w, step = msg.height, msg.width, msg.step
    pixel_bytes = channels * dtype.itemsize
    if not h or not w or step < w * pixel_bytes or len(msg.data) != h * step:
        raise ValueError(f"invalid {msg.encoding} layout: {w}x{h}, step={step}, "
                         f"{len(msg.data)} data bytes")
    # step is in *bytes*. Padding need not be a multiple of the pixel size.
    image = np.ndarray((h, w, channels), dtype=dtype, buffer=msg.data,
                       strides=(step, pixel_bytes, dtype.itemsize))
    if channels == 1:
        image = image[:, :, 0]
    if dtype.itemsize == 2:
        image = (image >> 8).astype(np.uint8)
    if conversion is not None:
        image = cv2.cvtColor(image, conversion)
    return np.ascontiguousarray(image)


def _compressed_gray(msg):
    if 'compresseddepth' in msg.format.lower():
        raise ValueError(f"unsupported depth image transport {msg.format!r}")
    if not len(msg.data):
        raise ValueError("empty compressed image")
    image = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"cannot decode compressed image ({msg.format!r})")
    if image.ndim == 3 and image.shape[2] in (3, 4):
        conversion = cv2.COLOR_BGR2GRAY if image.shape[2] == 3 else cv2.COLOR_BGRA2GRAY
        image = cv2.cvtColor(image, conversion)
    if image.dtype == np.uint16:
        image = (image >> 8).astype(np.uint8)
    if image.ndim != 2 or image.dtype != np.uint8:
        raise ValueError(f"unsupported decoded image: {image.shape}, {image.dtype}")
    return np.ascontiguousarray(image)


class BagImageDatasetReaderIterator(DatasetIterator):
    def __next__(self):
        return self.dataset.getImage(next(self.iter))


class BagImageDatasetReader(BagDatasetReader):
    _types = ('sensor_msgs/msg/Image', 'sensor_msgs/msg/CompressedImage')
    _iterator = BagImageDatasetReaderIterator

    def __init__(self, bagfile, imagetopic, bag_from_to=None, perform_synchronization=False,
                 bag_freq=None):
        super().__init__(bagfile, imagetopic, bag_from_to, perform_synchronization)
        self.uncompress = None
        self.CVB = cv_bridge.CvBridge()
        self.index = list(range(len(self.messages)))
        if bag_freq is not None:
            self.indices = self.truncateIndicesFromFreq(self.indices, bag_freq)

    def truncateIndicesFromFreq(self, indices, freq):
        hz = _number(freq, 'bag_freq')
        if hz <= 0:
            raise RuntimeError("bag_freq must be positive")
        min_delta_ns = math.ceil(_NS / hz)
        kept = []
        for i in indices:
            if not kept or self._header_ns[i] - self._header_ns[kept[-1]] >= min_delta_ns:
                kept.append(i)
        sm.logWarn(f"{self.topic}: kept {len(kept)} / {len(indices)} images (frequency)")
        return kept

    def numImages(self):
        return len(self.indices)

    def getImage(self, idx):
        msg = deserialize_message(self.messages[idx][1], self.msg_type)
        try:
            gray = (_raw_gray(msg) if self.msg_type_str == 'sensor_msgs/msg/Image'
                    else _compressed_gray(msg))
        except (ValueError, cv2.error) as exc:
            raise RuntimeError(f"{self.topic}[{idx}]: {exc}") from exc
        return self._time(idx), gray
