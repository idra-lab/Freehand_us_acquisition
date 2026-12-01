"""Exercise real server and offscreen GUI with synthetic TF, without hardware."""
import time
import rclpy
from geometry_msgs.msg import TransformStamped
from optitrack_handeye.tracking import Tracking

rclpy.init()
node = Tracking()
node.world = 'smoke_world'
node.camera = 'smoke_optical'
# Cancel camera discovery: this test supplies synthetic tracking transforms.
for timer in tuple(node.timers): timer.cancel()
try:
    node.start_calibrator()
    deadline = time.monotonic()+12
    while time.monotonic()<deadline:
        for parent,child in [(node.world,node.probe),(node.camera,node.marker)]:
            t=TransformStamped(); t.header.stamp=node.get_clock().now().to_msg()
            t.header.frame_id=parent; t.child_frame_id=child
            t.transform.rotation.w=1.; t.transform.translation.z=0.5
            node.tf.sendTransform(t)
        rclpy.spin_once(node,timeout_sec=0.05)
        assert all(p.poll() is None for p in node.children), 'Server or GUI exited unexpectedly'
    services=dict(node.get_service_names_and_types())
    assert '/d415/easy_handeye2/calibration/take_sample' in services, services
    node.preview.show()
    # Simulate GUI process exit without relying on offscreen Qt signal handling.
    node.children[1].kill()
    node.children[1].wait(timeout=5)
    node.start_calibrator()
    assert node.children[0].poll() is None
    assert node.preview.enabled
    print('PASS: preview works and closing GUI leaves tracking/server running', flush=True)
    print('PASS: server and offscreen GUI alive; calibration services available',flush=True)
finally:
    node.close(); node.destroy_node(); rclpy.shutdown()
