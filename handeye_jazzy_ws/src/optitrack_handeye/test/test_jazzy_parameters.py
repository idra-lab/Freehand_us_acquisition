import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.exceptions import ParameterUninitializedException
import pytest
from easy_handeye2.handeye_calibration import HandeyeCalibrationParametersProvider


def test_jazzy_typed_parameters_accept_overrides():
    context = rclpy.context.Context()
    rclpy.init(context=context)
    values = dict(name='regression', calibration_type='eye_on_base',
                  robot_base_frame='map', robot_effector_frame='probe',
                  tracking_base_frame='optical', tracking_marker_frame='marker')
    node = Node('parameter_regression', context=context,
                parameter_overrides=[Parameter(k, value=v) for k,v in values.items()])
    try:
        result = HandeyeCalibrationParametersProvider(node).read()
        for key,value in values.items(): assert getattr(result,key)==value
    finally:
        node.destroy_node(); context.shutdown()


def test_required_parameters_remain_required():
    context = rclpy.context.Context()
    rclpy.init(context=context)
    node = Node('required_parameter_regression', context=context)
    try:
        provider = HandeyeCalibrationParametersProvider(node)
        with pytest.raises(ParameterUninitializedException): provider.read()
    finally:
        node.destroy_node(); context.shutdown()
