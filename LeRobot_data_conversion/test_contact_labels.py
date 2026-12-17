import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'ros2_ws/src/clarius_ros2/scripts'))
from contact_labels import infer_contact
class Contact(unittest.TestCase):
    def infer(self, forces, dark=None):
        dark=dark or [True]*len(forces)
        q=[dict(frame_index=str(i),rejection_reasons='non_informative_image' if d else '',image_error='') for i,d in enumerate(dark)]
        f=[dict(frame_index=str(i),contact_sample_count=1 if v is not None else 0,contact_force_norm_mean_n=v) for i,v in enumerate(forces)]
        return list(infer_contact(q,f).values())
    def test_internal_spikes_and_boundaries(self):
        self.assertEqual(self.infer([2,.5,3,.4,2]),[1,0,0,0,1])
    def test_isolated_high_and_threshold(self):
        self.assertEqual(self.infer([3.92]),[1])
        self.assertEqual(self.infer([1.5]),[0])
    def test_invalid_breaks_inference(self):
        self.assertEqual(self.infer([.5,2,None,.5]),[0,1,-1,0])
    def test_informative_frame_breaks_interval(self):
        self.assertEqual(self.infer([.5,2,.5],[True,False,True]),[0,1,0])
    def test_missing_force_unknown_even_if_informative(self):
        self.assertEqual(self.infer([None],[False]),[-1])
    def test_local_reference_does_not_drift(self):
        import numpy as np
        from export_contact import ExportContact

        tracker = ExportContact()
        def label(value, fraction):
            tile = np.full(100, 255, dtype=np.uint8)
            tile[:fraction] = 0
            pixels = np.tile(tile.reshape(10, 10), (4, 4))
            return tracker.label({'contact_sample_count': 1, 'contact_force_norm_mean_n': value}, pixels)

        self.assertEqual(label(1.5, 50), 0)
        self.assertEqual(label(2, 90), 0)
        self.assertEqual(label(2, 99), 1)
        self.assertEqual(label(2, 50), 1)
        self.assertEqual(label(0.5, 90), 0)
        self.assertEqual(label(2, 99), 0)
        self.assertEqual(label(float('nan'), 99), -1)
        self.assertEqual(label(2, 99), 1)

    def test_bounded_unknown_runs_use_previous_contact(self):
        import numpy as np
        from export_contact import ExportContact, force_class, right_neighbors
        def infer(values):
            tracker = ExportContact()
            rows = [{'contact_sample_count': 1, 'contact_force_norm_mean_n': v} for v in values]
            right = right_neighbors([force_class(row) for row in rows])
            return [tracker.label(row, np.zeros((8, 8), np.uint8), right.get(i, -1))
                    for i, row in enumerate(rows)]
        self.assertEqual(infer([None, 2, None, None, 2, None]), [-1, 1, 1, 1, 1, -1])
        self.assertEqual(infer([1, 2, None, None, 1]), [0, 0, 0, 0, 0])
        self.assertEqual(infer([1, None, None, 2, None, None, 1]), [0, 0, 0, 1, 1, 1, 0])
        self.assertEqual(infer([None, None]), [-1, -1])

    def test_existing_export_update_preserves_pixels_and_timestamps(self):
        import tempfile, csv, json
        import pyarrow as pa
        import pyarrow.parquet as pq
        import datasets
        from add_contact_labels import update, KEY
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);session=root/'session';out=root/'export'
            (session/'quality_control').mkdir(parents=True)
            (session/'force_sensor').mkdir()
            (session/'quality_control/frame_quality.csv').write_text('frame_index,rejection_reasons,image_error\n1,non_informative_image,\n2,non_informative_image,\n3,non_informative_image,\n')
            (session/'force_sensor/force_by_frame.csv').write_text('frame_index,contact_sample_count,contact_force_norm_mean_n\n1,1,0.5\n2,0,\n3,1,0.6\n')
            (out/'data').mkdir(parents=True);(out/'meta/episodes').mkdir(parents=True)
            import io
            from PIL import Image
            buf = io.BytesIO()
            Image.new('RGB', (8, 8)).save(buf, format='PNG')
            ultrasound = {'bytes': buf.getvalue(), 'path': None}
            features=datasets.Features({'episode_index':datasets.Value('int64'), 'observation.meta.source_frame_index':datasets.Sequence(datasets.Value('int64'),length=1), 'stamp':datasets.Value('int64'), 'pixels':datasets.Value('binary'), 'observation.images.ultrasound':datasets.Image()})
            table=pa.table({'episode_index':[0]*3,'observation.meta.source_frame_index':[[1],[2],[3]],'stamp':[1795705636579884032+i for i in range(3)],'pixels':[b'a',b'b',b'c'],'observation.images.ultrasound':[ultrasound]*3}).replace_schema_metadata(features.arrow_schema.metadata)
            pq.write_table(table,out/'data/file.parquet',row_group_size=1)
            pq.write_table(pa.table({'episode_index':[0]}),out/'meta/episodes/file.parquet')
            (out/'meta/info.json').write_text(json.dumps({'features':{}}))
            for name in ['stats.json','conversion_report.json']:(out/'meta'/name).write_text('{}')
            (out/'meta/README.md').write_text('Test')
            update(session,out)
            result=pq.read_table(out/'data/file.parquet')
            self.assertEqual(result[KEY].to_pylist(),[0,0,0])
            from lerobot.datasets.feature_utils import get_hf_features_from_features
            hf = get_hf_features_from_features({KEY: {'dtype':'int64','shape':(1,),'names':['contact']}})
            self.assertEqual(result.schema.field(KEY).type, hf.arrow_schema.field(KEY).type)
            self.assertTrue(result.drop([KEY]).equals(table))
            self.assertEqual(json.loads((out/'meta/stats.json').read_text())[KEY]['count'],[3])
            update(session,out)
            self.assertTrue(pq.read_table(out/'data/file.parquet').equals(result,check_metadata=True))

if __name__=='__main__':unittest.main()
