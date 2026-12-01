from setuptools import setup

package_name = "mocap_sample_logger"

setup(
    name=package_name,
    version="0.0.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml", "README.md"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Antonella Rech",
    maintainer_email="antonella.rech@example.com",
    description="Manual OptiTrack logger for probe, scene and camera rigid bodies.",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "mocap_sample_logger = mocap_sample_logger.mocap_sample_logger_node:main",
        ],
    },
)
