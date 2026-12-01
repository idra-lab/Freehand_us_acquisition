from setuptools import setup
from glob import glob
setup(name='optitrack_handeye',version='0.1.0',packages=['optitrack_handeye'],
 data_files=[('share/ament_index/resource_index/packages',['resource/optitrack_handeye']),('share/optitrack_handeye',['package.xml']),('share/optitrack_handeye/launch',glob('launch/*.py'))],
 entry_points={'console_scripts':['tracking_bridge = optitrack_handeye.tracking:main']})
