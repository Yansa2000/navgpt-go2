"""Explicit fake acceptance metadata for unit tests; never used by service startup."""
from pathlib import Path
from navgpt.vla.acceptance import PROTOCOL


def accepted_info(model_path='/test/model'):
    return dict(view_num=1,view_names=['front'],raw_waypoint_prediction=True,
                waypoint_frame='camera_forward_left',waypoint_units='metres_radians',
                model_path=str(Path(model_path).resolve()),camera_names=['Front View'],camera_weights=[1.],
                max_nav_vis_tokens=3072,frame_cache='precompute',instance_id='fake-instance',
                checkpoint_validation={'format':'fake-test-only'},acceptance_required=True,
                acceptance=dict(instance_id='fake-instance',protocol=PROTOCOL,passed=True,scope='scenario_checks',
                                behaviors=['forward','left','right','stop'],waypoint_scale=[1.,1.,1.]))


def cases(encode):
    return [dict(name=behavior,behavior=behavior,
                 steps=[dict(rgb_front=encode(i),instruction='accept-'+behavior) for i in (10,20)],
                 expected=dict(x_m=[-1.,1.],y_m=[-1.,1.],yaw_rad=[-1.,1.]))
            for behavior in ('forward','left','right','stop')]
