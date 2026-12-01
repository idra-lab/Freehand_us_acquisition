#!/usr/bin/env python3
"""Finish camera association, previews and all-depth point clouds after a session closes."""
import argparse
import fcntl
import json
from pathlib import Path
import time
import traceback


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session',type=Path)
    parser.add_argument('--namespace',default='realsense')
    parser.add_argument('--camera',action='append',choices=('d415','d435'))
    parser.add_argument('--tolerance-ms',type=float,default=25.)
    parser.add_argument('--wait-for-session',type=float,default=180.)
    parser.add_argument('--no-pointclouds',action='store_true')
    args=parser.parse_args(argv)
    session=args.session.resolve();folder=session/'realsense';folder.mkdir(exist_ok=True)
    with (folder/'postprocess.lock').open('a') as lock:
        try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: raise RuntimeError('Camera finalization already running for this session')
        state={'session':str(session),'state':'running','stage':'waiting for saved session','started_unix':time.time()}
        status=folder/'postprocess_status.json'
        def save():
            temp=status.with_suffix('.json.tmp');temp.write_text(json.dumps(state,indent=2)+'\n');temp.replace(status)
        save()
        try:
            deadline=time.monotonic()+args.wait_for_session
            required=('session.json','synchronization/frame_time_mapping.csv','realsense/raw_bag/metadata.yaml','realsense/factory_calibration.yaml')
            while True:
                ready=all((session/p).is_file() for p in required)
                if ready:
                    try:
                        data=json.loads((session/'session.json').read_text())
                        ready=bool(data.get('end_timestamp'))
                    except (ValueError,OSError): ready=False
                if ready: break
                if time.monotonic()>=deadline: raise TimeoutError('Session/bag/calibration did not finish saving')
                time.sleep(.25)
            import associate_realsense_to_clarius as associate
            import export_session_camera_preview as preview
            import generate_session_pointclouds as clouds
            cameras=[]
            for camera in args.camera or ('d415','d435'): cameras+=['--camera',camera]
            state['stage']='associating all ultrasound frames';save()
            associate.main([str(session),'--namespace',args.namespace,'--tolerance-ms',str(args.tolerance_ms),*cameras])
            state['stage']='exporting RGB/depth previews and tracking';save()
            preview.main([str(session)])
            if not args.no_pointclouds:
                state['stage']='generating every depth point cloud';save()
                if clouds.main([str(session),'--all-depth-frames','--format','npz','--overwrite',*cameras]):
                    raise RuntimeError('Some requested depth clouds could not be generated')
            state.update(state='complete',stage='complete',finished_unix=time.time());save()
            return 0
        except Exception as error:
            state.update(state='failed',error=str(error),finished_unix=time.time());save()
            traceback.print_exc();return 1

if __name__=='__main__':
    raise SystemExit(main())
