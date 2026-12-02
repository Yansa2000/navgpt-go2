"""VLA HTTP camera contract, shared without importing model dependencies."""
import math

VIEW_ORDERS = {1: ('front',), 4: ('front', 'right', 'back', 'left')}


def view_names(view_num=4):
    if type(view_num) is not int or view_num not in VIEW_ORDERS:
        raise ValueError('vla.view_num must be 1 or 4')
    return VIEW_ORDERS[view_num]


def validate_camera_config(view_num=4, camera_weights=None, camera_names=None):
    view_names(view_num)
    if camera_weights is not None:
        if (not isinstance(camera_weights, list) or len(camera_weights) != view_num
                or any(isinstance(w, bool) or not isinstance(w, (int, float))
                       or not math.isfinite(w) or w <= 0 for w in camera_weights)):
            raise ValueError('vla.camera_weights must contain view_num positive finite numbers')
    if camera_names is not None:
        if (not isinstance(camera_names, list) or len(camera_names) != view_num
                or any(not isinstance(name, str) or not name.strip() for name in camera_names)):
            raise ValueError('vla.camera_names must contain view_num nonempty strings')
