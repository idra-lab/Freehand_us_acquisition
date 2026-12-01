"""Hardware-free tests: real ROS messages, no DDS participant required."""
import csv
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from mocap4r2_msgs.msg import RigidBodies, RigidBody, Marker
from mocap_sample_logger.mocap_sample_logger_node import MocapSampleLogger, CSV_FIELDS


class CaptureTest(unittest.TestCase):
    def test_two_bodies_without_base_or_cameras(self):
        with tempfile.TemporaryDirectory() as directory:
            node = MocapSampleLogger.__new__(MocapSampleLogger)
            node.get_logger = Mock(return_value=Mock())
            node.probe_rigid_body_name = '2'
            node.phantom_rigid_body_name = '1'
            node.robot_base_rigid_body_name = ''
            node.d415_rigid_body_name = node.d435_rigid_body_name = ''
            node.capture_samples = 2
            node._saved_samples = 0
            node._last_saved_stamp = None
            node._latest_rigid_bodies = None
            node._lock = threading.Lock()
            node.append_csv = False
            node.csv_path = Path(directory)/'capture.csv'
            node.csv_fields = [f for f in CSV_FIELDS if not f.startswith(('robot_base_', 'd415_', 'd435_'))]
            node._initialize_csv()
            msg = RigidBodies()
            msg.header.stamp.sec = 1
            probe = RigidBody(); probe.rigid_body_name = '2'; probe.pose.orientation.w = 1.0
            phantom = RigidBody(); phantom.rigid_body_name = '1'; phantom.pose.orientation.w = 1.0
            for i in range(6):
                marker = Marker(); marker.marker_index = i+1
                marker.translation.x = float(i)/100
                probe.markers.append(marker)
            phantom.markers = list(probe.markers[:4])
            msg.rigidbodies = [probe, phantom]
            with patch('rclpy.shutdown') as shutdown:
                node._on_rigid_bodies(msg)
                self.assertEqual(node._saved_samples, 1)
                node._on_rigid_bodies(msg) # duplicate timestamp
                self.assertEqual(node._saved_samples, 1)
                msg.header.stamp.sec = 2
                msg.rigidbodies = [probe] # phantom absent: don't write a phantom at the origin
                node._on_rigid_bodies(msg)
                self.assertEqual(node._saved_samples, 1)
                msg.rigidbodies = [probe, phantom]
                node._on_rigid_bodies(msg)
                self.assertEqual(node._saved_samples, 2)
                shutdown.assert_called_once()
            with node.csv_path.open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]['probe_rigid_body_name'], '2')
            self.assertEqual(rows[0]['phantom_rigid_body_name'], '1')
            self.assertNotIn('robot_base_rigid_body_name', rows[0])


if __name__ == '__main__':
    unittest.main()
