import os
import sys

from ament_index_python.packages import get_package_share_directory
import launch
import launch_ros.actions
import launch_ros.parameter_descriptions
import yaml


def generate_launch_description():
    ld = launch.LaunchDescription([
        # Root EtherCAT and user GUI must not depend on shared-memory permissions.
        launch.actions.SetEnvironmentVariable('FASTDDS_BUILTIN_TRANSPORTS', 'UDPv4'),
        launch.actions.DeclareLaunchArgument(
            name='time_step', default_value='0.01',
            description='EtherCAT/ROS cycle in seconds (0.01 = 100 Hz); not sensor ADC rate'
        ),
        launch.actions.DeclareLaunchArgument('sinc_filter_size', default_value='32'),
        launch.actions.DeclareLaunchArgument('fir_disable', default_value='true'),
        launch.actions.DeclareLaunchArgument('chop_enable', default_value='false'),
        launch.actions.DeclareLaunchArgument('fast_enable', default_value='false'),
        launch.actions.DeclareLaunchArgument(
            name='ft_sensor_a_name',
            default_value='ft_sensor0'
        ),
        launch.actions.DeclareLaunchArgument(
            name='ethercat_bus',
            default_value='enx6c1ff7c1db75'
        ),
        launch_ros.actions.Node(
            package='rokubimini_ethercat',
            executable='rokubimini_ethercat_bus_manager_node',
            name='bus0',
            output='screen',
            on_exit=launch.actions.Shutdown(),
            parameters=[
                os.path.join(get_package_share_directory('rokubimini'), 'config', 'rokubimini_sensor.yaml'),
                {
                    'force_torque_filter/' + name:
                        launch_ros.parameter_descriptions.ParameterValue(
                            launch.substitutions.LaunchConfiguration(name), value_type=value_type)
                    for name, value_type in (
                        ('sinc_filter_size', int),
                        ('fir_disable', bool),
                        ('chop_enable', bool),
                        ('fast_enable', bool),
                    )
                },
                {
                    'num_spinners': 3
                },
                {
                    'time_step': launch_ros.parameter_descriptions.ParameterValue(
                        launch.substitutions.LaunchConfiguration('time_step'), value_type=float)
                },
                {
                    'ethercat_bus': launch.substitutions.LaunchConfiguration('ethercat_bus')
                },
                {
                    'rokubiminis': ['ft_sensor0']  # ['ft_sensor0', 'ft_sensor1']
                },
                {
                    'rokubiminis/ft_sensor0/name': launch.substitutions.LaunchConfiguration('ft_sensor_a_name')
                },
                {
                    'rokubiminis/ft_sensor0/product_name': 'BFT-SENS-ECAT-M8'
                },
                {
                    'rokubiminis/ft_sensor0/ethercat_address': 1
                }
            ]
        )
    ])
    return ld


if __name__ == '__main__':
    generate_launch_description()
