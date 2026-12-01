import csv
from pathlib import Path
import tempfile
import unittest
import numpy as np
from pointclouds import PointCloudExporter, read_cloud

class PointCloudTests(unittest.TestCase):
    def source(self, root, **overrides):
        session=root/'session';(session/'synchronization').mkdir(parents=True)
        path=session/'cloud.npz'
        np.savez_compressed(path,xyz=np.array([[.1,.2,1]],dtype='<f4'),rgb=np.array([[1,2,3]],dtype='u1'))
        row=dict(frame_index=0,camera='d415',depth_index=2,color_index=3,pointcloud_valid=1,
                 path='cloud.npz',point_count=1,frame_id='d415_depth_optical_frame')
        row.update(overrides)
        with (session/'synchronization/pointcloud_by_frame.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=row);w.writeheader();w.writerow(row)
        return session

    def test_exact_pair_matching_and_deduplication(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);session=self.source(root)
            e=PointCloudExporter(session,root/'export',{'d415':'d415_depth_optical_frame'})
            a=e.add('d415',2,3)
            self.assertEqual(a,e.add('d415',2,3));self.assertEqual(len(e.exported),1)
            self.assertIsNone(e.add('d415',2,4))  # same depth, different RGB is not the same cloud
            e.mode='required'
            with self.assertRaisesRegex(ValueError,'No saved point cloud'):e.add('d415',9,3)

    def test_missing_saved_file_is_optional_unless_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);session=self.source(root)
            (session/'cloud.npz').unlink()
            exporter=PointCloudExporter(session,root/'export',{'d415':'d415_depth_optical_frame'})
            self.assertIsNone(exporter.add('d415',2,3))
            self.assertEqual(exporter.missing,1)
            self.assertEqual(exporter.exported,{})
            exporter.mode='required'
            with self.assertRaises(FileNotFoundError):exporter.add('d415',2,3)

    def test_invalid_source_rejected(self):
        for override in ({'path':'../outside.npz'},{'frame_id':'wrong_optical_frame'}):
            with tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);session=self.source(root,**override)
                with self.assertRaises(ValueError):PointCloudExporter(session,root/'export',{'d415':'d415_depth_optical_frame'})
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);session=self.source(root,point_count=2)
            e=PointCloudExporter(session,root/'export',{'d415':'d415_depth_optical_frame'})
            with self.assertRaisesRegex(ValueError,'Point count'):e.add('d415',2,3)

    def test_legacy_ply_coordinates_are_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'cloud.ply'
            xyz=np.array([[.1234567,-.02,1.2345]],dtype='<f4');rgb=np.array([[1,200,255]],dtype='u1')
            values=np.empty(1,dtype=[('xyz','<f4',(3,)),('rgb','u1',(3,))]);values['xyz']=xyz;values['rgb']=rgb
            p.write_bytes(b'ply\nformat binary_little_endian 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n'+values.tobytes())
            x,c=read_cloud(p);np.testing.assert_array_equal(x,xyz);np.testing.assert_array_equal(c,rgb)
            p.write_bytes(p.read_bytes()[:-1])
            with self.assertRaisesRegex(ValueError,'Truncated'):read_cloud(p)

if __name__=='__main__':unittest.main()
