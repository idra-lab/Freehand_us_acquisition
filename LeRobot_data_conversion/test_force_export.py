"""Intermediate Parquet regression for corrected forces before world rotation."""
import csv,hashlib,json,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image
import yaml
import force_source
import session_to_lerobot as exporter


def write_csv(path, records):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)


class ForceExport(unittest.TestCase):
    def test_actual_corrected_wrench_export_and_provenance(self):
        import pyarrow.parquet as pq
        with tempfile.TemporaryDirectory(prefix='force_export_') as tmp:
            root=Path(tmp);session=root/'session';session.mkdir();corrected=root/'corrected';corrected.mkdir()
            (session/'session.json').write_text(json.dumps({'session_id':'synthetic_force_export','task':'Force export regression'}))
            active=exporter.PROJECT/'ros2_ws/src/clarius_ros2/config/bota_active_payload.yaml'
            model=yaml.safe_load(active.read_text())
            (session/'calibration').mkdir();(session/'calibration/bota_active_payload.yaml').write_text(active.read_text())
            frames=[];poses=[];raw=[];contact=[]
            for i in range(5):
                ns=1794407436000000000+i*50000000
                rel=f'clarius/processed/frame_{i:08d}.pgm';p=session/rel;p.parent.mkdir(parents=True,exist_ok=True)
                Image.fromarray(np.full((32,48),i,dtype=np.uint8)).save(p)
                frames.append(dict(frame_index=i,path=rel,ros_stamp_sec=ns//10**9,ros_stamp_nanosec=ns%10**9,clarius_timestamp_ns=i*50000000,width=48,height=32,encoding='mono8',dataset_valid=1,pixel_spacing_mm=.1))
                poses.append(dict(frame_index=i,role='probe',rigid_body_name='2',pose_valid=1,frame_synchronized_timestamp_ns=ns,x=0,y=0,z=0,qx=0,qy=0,qz=0,qw=1))
                raw.append(dict(frame_index=i, sample_count=2, contact_sample_count=2,
                                force_frame_id='ft_sensor0_wrench',
                                **{k:float(i+j+1) for j,k in enumerate(exporter.WRENCH)},
                                **{'contact_'+k:float(i+j+10) for j,k in enumerate(exporter.WRENCH)}))
                contact.append(dict(raw[-1], **{'contact_'+k:float(i+j+.5) for j,k in enumerate(exporter.WRENCH)}))
            contact[-1]['contact_sample_count']='0'
            write_csv(session/'clarius/processed/frame_metadata.csv',frames)
            write_csv(session/'mocap/rigid_bodies_by_frame.csv',poses)
            write_csv(session/'force_sensor/force_by_frame.csv',raw)
            write_csv(corrected/'force_by_frame.csv',contact)
            (corrected/'wrench.csv').write_text('frame_id\nft_sensor0_wrench\n')
            (corrected/'bota_payload.yaml').write_text(active.read_text())
            meta=dict(source_session=str(session),model=model,tare_frame_indices=[2,10],source_sha256={'force_sensor/force_by_frame.csv':hashlib.sha256((session/'force_sensor/force_by_frame.csv').read_bytes()).hexdigest()})
            (corrected/'force_reprocessing.json').write_text(json.dumps(meta))
            config=root/'overrides.yaml';config.write_text(yaml.safe_dump({'sessions':[dict(source_session=str(session),force_directory=str(corrected),label='Calibrated payload; corrected frame; test fixture')]}))
            out=root/'export'
            with patch.object(force_source,'CONFIG',config),patch.object(sys,'argv',['session_to_lerobot',str(session),'--output',str(out),'--fps','20','--cameras','off','--pointclouds','off']):
                with patch.object(exporter, 'convert', exporter._convert_recorded):
                    exporter.main()
                bad=dict(meta,source_session=str(root/'other'))
                (corrected/'force_reprocessing.json').write_text(json.dumps(bad))
                with self.assertRaisesRegex(ValueError,'another session'):force_source.resolve_force_source(session)
                (corrected/'force_reprocessing.json').write_text(json.dumps(meta))
                with (session/'force_sensor/force_by_frame.csv').open('a') as f:f.write('\n')
                with self.assertRaisesRegex(ValueError,'checksum mismatch'):force_source.resolve_force_source(session)
            data=pq.read_table(next((out/'data').rglob('*.parquet'))).to_pydict()
            for i in range(5):
                np.testing.assert_allclose(data['observation.meta.force_torque'][i],[float(raw[i][k]) for k in exporter.WRENCH],rtol=1e-6)
                if i<4:
                    expected=[float(contact[i]['contact_'+k]) for k in exporter.WRENCH]
                    np.testing.assert_allclose(data['observation.meta.contact_force_torque'][i],expected,rtol=1e-6,atol=1e-7)
                else:
                    self.assertEqual(data['observation.meta.contact_force_valid'][i],0)
                    np.testing.assert_equal(data['observation.meta.contact_force_torque'][i],np.zeros(6))
            fm=json.loads((out/'meta/coordinate_frames.json').read_text())['features']['observation.meta.contact_force_torque']
            self.assertEqual(fm['expression_frame_ids'],['ft_sensor0_wrench'])
            self.assertIn('force_compensation_override',fm['source'])
            self.assertEqual(fm['compensation_metadata']['reprocessing']['model']['mass_kg'],.5241267082)
            self.assertEqual(fm['compensation_metadata']['reprocessing']['model']['com_sensor_m'],[.0005269181867,.000626105143,.08061243932])
            self.assertFalse((out/'meta/calibration_checksums.json').exists())
            self.assertFalse((out/'meta/source').exists())
            self.assertFalse((out/'meta/calibration/force_compensation_override/force_by_frame.csv').exists())
            self.assertTrue((out/'meta/calibration/acquisition/bota_active_payload.yaml').exists())
            self.assertTrue((out/'meta/calibration/force_compensation_override/bota_payload.yaml').exists())
            self.assertFalse(force_source.resolve_force_source(root/'unregistered')['override'])

if __name__=='__main__':unittest.main()
