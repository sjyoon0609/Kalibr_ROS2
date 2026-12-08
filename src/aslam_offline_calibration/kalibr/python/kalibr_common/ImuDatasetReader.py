import numpy as np
from rclpy.serialization import deserialize_message

from ._bag_dataset import BagDatasetReader, DatasetIterator


class BagImuDatasetReaderIterator(DatasetIterator):
    def __next__(self):
        return self.dataset.getMessage(next(self.iter))


class BagImuDatasetReader(BagDatasetReader):
    _types = ('sensor_msgs/msg/Imu',)
    _iterator = BagImuDatasetReaderIterator

    def __init__(self, bagfile, imutopic, bag_from_to=None, perform_synchronization=False):
        super().__init__(bagfile, imutopic, bag_from_to, perform_synchronization)

    def numMessages(self):
        return len(self.indices)

    def getMessage(self, idx):
        msg = deserialize_message(self.messages[idx][1], self.msg_type)
        w, a = msg.angular_velocity, msg.linear_acceleration
        omega = np.array([w.x, w.y, w.z], dtype=np.float64)
        alpha = np.array([a.x, a.y, a.z], dtype=np.float64)
        if not (np.isfinite(omega).all() and np.isfinite(alpha).all()):
            raise RuntimeError(f"{self.topic}[{idx}]: non-finite IMU angular velocity or acceleration")
        return self._time(idx), omega, alpha
