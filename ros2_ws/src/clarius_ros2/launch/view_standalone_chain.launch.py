from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import Command, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare

#visualize the chain clarius+Bota in RViz

def _nodes(context):
    handle_case = LaunchConfiguration("handle_case").perform(context)
    if handle_case not in ("case_1", "case_2"):
        raise RuntimeError("handle_case must be 'case_1' or 'case_2'")

    xacro_file = PathJoinSubstitution(
        [FindPackageShare("clarius_ros2"), "urdf", "clarius_bota_probe.urdf.xacro"]
    )
    robot_description = ParameterValue(
        Command(["xacro ", xacro_file, " handle_case:=", handle_case,
                 " use_shell:=", LaunchConfiguration("use_shell"),
                 " 45_gradi:=", LaunchConfiguration("45_gradi")]),
        value_type=str,
    )
    rviz_config = PathJoinSubstitution(
        [FindPackageShare("clarius_ros2"), "config", "standalone_chain.rviz"]
    )
    return [
        Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            output="screen",
            parameters=[{"robot_description": robot_description}],
        ),
        Node(
            package="rviz2",
            executable="rviz2",
            output="screen",
            arguments=["-d", rviz_config],
        ),
    ]


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "handle_case",
                default_value="case_1",
                description="Standalone handle geometry: case_1 or case_2.",
            ),
            DeclareLaunchArgument(
                "use_shell", default_value="false", choices=["true", "false"],
                description="Use the Clarius + shell mesh (geometry only).",
            ),
            DeclareLaunchArgument(
                "45_gradi", default_value="false", choices=["true", "false"],
                description="Rotate the probe by an additional 45 degrees about the Bota axis.",
            ),
            OpaqueFunction(function=_nodes),
        ]
    )
