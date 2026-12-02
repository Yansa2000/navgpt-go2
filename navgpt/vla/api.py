"""NavGPT VLA adaptive multi-view inference service.

Uses NavGPTVLA for inference with multi-resolution image caching and adaptive
token allocation. Each /act call runs a fresh inference and returns a TELEPORT
action toward the second predicted waypoint, together with all eight waypoints.

This module is derived from VLNCE-EVAL by EPIC Lab, released under the MIT
license (see navgpt/vla/LICENSE).

Start it with ``python -m navgpt.vla --config <experiment.yaml>``.
"""
from __future__ import annotations

import sys
import os
from types import SimpleNamespace
import atexit
import logging
import signal
import time
from navgpt.timing import Span
from .views import view_names, validate_camera_config

# ---------------------------------------------------------------------------
# NavGPT VLA service — inference and TELEPORT conversion
# ---------------------------------------------------------------------------

class NavGPTVLAService:
    """Wrap NavGPTVLA and convert its next waypoint into a TELEPORT action.

    The service deliberately performs one inference per ``/act`` request. It has
    no action queue; the only retained state is visual history inside the VLA."""

    def __init__(self, agent):
        self.agent = agent

    def reset(self) -> None:
        self.agent.reset()

    def act(self, images, text, global_gps, global_compass, is_stuck):
        state = {"position": global_gps, "orientation": global_compass}

        # Run inference every step (matching NaVid behavior — no action buffering)
        navigation = self.agent.act(images, text)

        from .navigation import update_agent_state, add_is_stuck

        # Use waypoint[1] as the action (matching NaVid)
        with Span("vla.action_conversion", "waypoint_to_action"):
            action = update_agent_state(
                current_global_state=state,
                relative_change={"x": navigation[1][0], "y": navigation[1][1], "theta": navigation[1][2]},
            )
            return add_is_stuck(action, is_stuck), navigation


# ---------------------------------------------------------------------------
# Flask app
# ---------------------------------------------------------------------------

# Service options; an experiment's `vla:` section overrides them (navgpt.settings).
DEFAULTS = {
    "model_path": None,
    "require_acceptance": False,
    "result_path": "results",         # holds the service log
    "host": "0.0.0.0",
    "port": 8000,
    "robot_type": "habitat_nav",
    "view_num": 4,
    "camera_names": None,
    "frame_cache": "precompute",      # or "on_demand"
    # adaptive visual-token allocation
    "max_nav_vis_tokens": 3072,
    "temporal_decay": 2.0,
    "camera_weights": None,
    "min_tokens_per_image": 4,
    "max_tokens_per_image": 196,
    "max_sample_size": 16,
    "gpu_memory_fraction": 0.0,       # >0 caps this process's share of the GPU
}


def main(options: dict):
    unknown = set(options) - set(DEFAULTS)
    if unknown:
        raise ValueError("unknown VLA service option(s): {}".format(sorted(unknown)))
    args = SimpleNamespace(**{**DEFAULTS, **options})
    validate_camera_config(args.view_num, args.camera_weights, args.camera_names)
    if not args.model_path:
        raise ValueError("model_path is required")

    # --- Logging ---
    os.makedirs(args.result_path, exist_ok=True)
    log_path = os.path.join(args.result_path, f"server_{args.port}.log")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.FileHandler(log_path), logging.StreamHandler(sys.stderr)],
    )
    logger = logging.getLogger(__name__)
    logger.info("Server starting on port %d, log: %s", args.port, log_path)

    def _excepthook(exc_type, exc_value, exc_tb):
        logger.critical("Uncaught exception", exc_info=(exc_type, exc_value, exc_tb))
        sys.__excepthook__(exc_type, exc_value, exc_tb)
    sys.excepthook = _excepthook

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGABRT):
        signal.signal(sig, lambda s, f: (
            logger.error("Signal %s, shutting down", signal.Signals(s).name),
            sys.exit(1),
        ))
    atexit.register(lambda: logger.info("Server exited (port %d)", args.port))

    checkpoint_validation = None
    if args.require_acceptance:
        from .checkpoint import validate_checkpoint
        checkpoint_validation = validate_checkpoint(args.model_path)

    # Import lazily so `python -m navgpt.vla --help` remains a cheap check.
    from .agent import NavGPTVLA

    # --- Cap GPU memory so 2 models can share one GPU ---
    gpu_mem_frac = float(args.gpu_memory_fraction or 0)
    if gpu_mem_frac > 0:
        import torch
        torch.cuda.set_per_process_memory_fraction(gpu_mem_frac)
        logger.info("Set GPU memory fraction to %.2f", gpu_mem_frac)

    # --- Build agent + server ---
    try:
        agent = NavGPTVLA(
            model_path=args.model_path,
            view_num=args.view_num,
            camera_names=args.camera_names,
            camera_weights=args.camera_weights,
            max_nav_vis_tokens=args.max_nav_vis_tokens,
            temporal_decay=args.temporal_decay,
            min_tokens_per_image=args.min_tokens_per_image,
            max_tokens_per_image=args.max_tokens_per_image,
            max_sample_size=args.max_sample_size,
            frame_cache=args.frame_cache,
            robot_type=args.robot_type,
        )
        server = NavGPTVLAService(agent=agent)
    except Exception:
        logger.critical("Fatal error during initialisation", exc_info=True)
        sys.exit(1)

    app = create_app(server, vars(args), checkpoint_validation=checkpoint_validation)

    logger.info("Server ready, listening on %s:%d", args.host, args.port)
    app.run(host=args.host, port=args.port)



def create_app(server, options=None, checkpoint_validation=None):
    """Create the HTTP app around a ready agent, without loading model weights."""
    args = SimpleNamespace(**{**DEFAULTS, **(options or {})})
    validate_camera_config(args.view_num, args.camera_weights, args.camera_names)
    cameras = view_names(args.view_num)
    if server.agent.view_num != args.view_num:
        raise ValueError('agent view_num does not match service configuration')
    logger = logging.getLogger(__name__)
    import numpy as np
    import quaternion
    from flask import Flask, request, jsonify
    from .images import decode_base64_to_image

    app = Flask(__name__)
    app.config['MAX_CONTENT_LENGTH'] = 32 * 1024 * 1024
    import uuid
    from pathlib import Path
    instance_id = uuid.uuid4().hex
    acceptance = {'report': None}
    from navgpt.timing import Span, trace_context
    from flask import g

    @app.before_request
    def timing_begin():
        g.nav_trace = trace_context(request.headers.get("X-NavGPT-Trace-Id"),
                                    request.headers.get("X-NavGPT-Parent-Span-Id"))
        g.nav_trace.__enter__()
        g.nav_span = Span("vla.server", request.path)
        g.nav_span.__enter__()

    @app.teardown_request
    def timing_end(error):
        if hasattr(g, "nav_span"):
            g.nav_span.__exit__(type(error) if error else None, error, None)
            g.nav_trace.__exit__(type(error) if error else None, error, None)
            del g.nav_span
            del g.nav_trace


    def decode_views(data):
        if not isinstance(data, dict):
            raise ValueError('request must be a JSON object')
        if 'view_num' in data:
            view_names(data['view_num'])
            if data['view_num'] != args.view_num:
                raise ValueError('request view_num does not match service view_num')
        expected = {'rgb_' + name for name in cameras}
        extra = {key for key in data if key.startswith('rgb_')} - expected
        if extra:
            raise ValueError('unexpected camera fields: ' + ', '.join(sorted(extra)))
        images = []
        for name in cameras:
            key = 'rgb_' + name
            if not isinstance(data.get(key), str) or not data[key]:
                raise ValueError('missing or invalid image: ' + key)
            try:
                image = decode_base64_to_image(data[key])
            except Exception as exc:
                raise ValueError('invalid image: ' + key) from exc
            if image is None:
                raise ValueError('invalid image: ' + key)
            images.append(image)
        return images

    # All history mutations share one lock, including reset and passive observations.
    import functools
    from .prediction_queue import PredictionQueue, PredictionCancelled
    prediction_queue = PredictionQueue()
    prediction_session = {'task_id': None}
    def serialized(fn):
        @functools.wraps(fn)
        def wrapper(*a, **kw):
            data = request.get_json(silent=True) or {}
            if not isinstance(data, dict):
                data = {}
            try:
                budget = float(data.get('request_budget_s', 300.))
                import math
                if not math.isfinite(budget) or not 0 < budget <= 3600:
                    raise ValueError('request_budget_s must be in (0, 3600]')
                with prediction_queue.enter(data.get('task_id'), data.get('request_id'), budget,
                                            reset=fn.__name__ == 'reset') as check:
                    check()
                    result = fn(*a, **kw)
                return result
            except PredictionCancelled as exc:
                return jsonify({'error': str(exc)}), 409
            except (ValueError, TypeError) as exc:
                return jsonify({'error': str(exc)}), 400
        return wrapper

    @app.route('/cancel', methods=['POST'])
    def cancel_predictions():
        # Must bypass inference serialization so it can wake queued requests.
        data = request.get_json(silent=True)
        if (not isinstance(data, dict) or not isinstance(data.get('task_id'), str)
                or not data['task_id'] or not isinstance(data.get('request_ids', []), list)
                or any(not isinstance(item, str) for item in data.get('request_ids', []))):
            return jsonify({'error': 'task_id and request_ids are required'}), 400
        prediction_queue.cancel(data['task_id'], data.get('request_ids', []))
        return jsonify({'cancelled': True})

    # --- Routes ---
    @app.route('/info', methods=['GET'])
    def info():
        return jsonify({
            "model_name": "navgpt-vla",
            "model_path": str(Path(args.model_path).expanduser().resolve()),
            "instance_id": instance_id,
            "checkpoint_validation": checkpoint_validation,
            "acceptance_required": args.require_acceptance,
            "acceptance": acceptance['report'],
            "history_observe": True,
            "raw_waypoint_prediction": True,
            "waypoint_frame": "camera_forward_left",
            "waypoint_units": "metres_radians",
            "robot_type": args.robot_type,
            "seeded_reset": True,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "model_version": os.path.basename(args.model_path),
            "max_nav_vis_tokens": args.max_nav_vis_tokens,
            "frame_cache": args.frame_cache,
            "view_num": args.view_num,
            "view_names": list(cameras),
            "camera_weights": server.agent.camera_weights,
            "camera_names": server.agent.camera_names,
        })

    @app.route('/acceptance', methods=['POST'])
    @serialized
    def model_acceptance():
        if args.view_num != 1 or prediction_session['task_id'] is not None:
            return jsonify({'error': 'acceptance requires an idle single-front service'}), 409
        # A failed/repeated acceptance revokes the previous result immediately.
        acceptance['report'] = None
        try:
            from .acceptance import run_cases
            data = request.get_json(silent=True)
            if not isinstance(data, dict):
                raise ValueError('acceptance body must be a mapping')
            report = run_cases(server.agent, data['cases'], data['waypoint_scale'], decode_views)
            report.update(instance_id=instance_id, model_path=str(Path(args.model_path).expanduser().resolve()),
                          checkpoint_validation=checkpoint_validation)
            acceptance['report'] = report
            return jsonify(report)
        except (ValueError, TypeError, KeyError) as exc:
            return jsonify({'error': str(exc)}), 400

    @app.route('/reset', methods=['POST'])
    @serialized
    def reset():
        try:
            data = request.json
            server.reset()
            prediction_session['task_id'] = data.get('task_id') if isinstance(data, dict) else None
            server.agent.audit_history = bool(data and data.get('seed') is not None)
            if server.agent.audit_history:
                import random
                import torch
                seed = int(data['seed'])
                random.seed(seed)
                np.random.seed(seed % (2**32))
                torch.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
            return jsonify({"status": "reset complete"})
        except Exception:
            logger.exception("Error in /reset")
            return jsonify({"error": "internal server error"}), 500

    @app.route('/state', methods=['GET'])
    @serialized
    def audit_state():
        import hashlib
        import pickle
        import random
        import torch
        rng = hashlib.sha256(pickle.dumps((random.getstate(), np.random.get_state())))
        rng.update(torch.get_rng_state().cpu().numpy().tobytes())
        # Only the current GPU is owned by this VLA process.
        if torch.cuda.is_available():
            rng.update(torch.cuda.get_rng_state().cpu().numpy().tobytes())
        return jsonify({'history_sha256': server.agent.history_digest.hexdigest(),
                        'history_frames': len(server.agent.rgb_lists[0]),
                        'cache_steps': sorted(server.agent.multi_res_cache),
                        'rng_sha256': rng.hexdigest()})

    @app.route('/observe', methods=['POST'])
    @serialized
    def observe_history():
        if prediction_session['task_id'] is not None:
            return jsonify({'error': 'robot prediction session owns this service'}), 409
        try:
            images = decode_views(request.get_json(silent=True))
        except ValueError as exc:
            return jsonify({'error': str(exc)}), 400
        try:
            server.agent.observe_history(images)
            return jsonify({'status': 'observed', 'frames': len(server.agent.rgb_lists[0]),
                            'view_num': args.view_num})
        except Exception:
            logger.exception('Error in /observe')
            return jsonify({'error': 'internal server error'}), 500

    @app.route('/predict', methods=['POST'])
    @serialized
    def predict():
        # Raw local waypoints for real robots: no Habitat pose or teleport conversion.
        try:
            data = request.get_json(silent=True)
            images = decode_views(data)
            if args.view_num != 1:
                raise ValueError('robot waypoint prediction requires view_num=1')
            if not isinstance(data.get('text'), str) or not data['text'].strip():
                raise ValueError('text must be a nonempty instruction')
            if not isinstance(data.get('request_id'), str) or not isinstance(data.get('reference'), dict):
                raise ValueError('request_id and reference are required')
            if not data.get('task_id') or data['task_id'] != prediction_session['task_id']:
                return jsonify({'error': 'prediction session mismatch; reset for this task first'}), 409
        except (ValueError, TypeError) as exc:
            return jsonify({'error': str(exc)}), 400
        try:
            if args.require_acceptance:
                report = acceptance['report'] or {}
                if not report.get('passed') or not checkpoint_validation:
                    return jsonify({'error': 'model acceptance required; run accept-go2-vla'}), 409
            server.agent.last_model_duration_s = None
            inference_started = time.perf_counter()
            navigation = server.agent.act(images, data['text'])
            inference_duration = time.perf_counter() - inference_started
            import math
            if (not isinstance(navigation, list) or len(navigation) < 2 or
                    any(not isinstance(w, (list, tuple)) or len(w) != 3 or
                        any(not math.isfinite(float(v)) for v in w) for w in navigation)):
                raise RuntimeError('invalid predicted waypoint array')
            return jsonify(dict(navigation=navigation, request_id=data['request_id'],
                                task_id=data['task_id'], reference=data['reference'],
                                inference_duration_s=inference_duration,
                                model_duration_s=server.agent.last_model_duration_s,
                                waypoint_frame='camera_forward_left', waypoint_units='metres_radians'))
        except Exception:
            logger.exception('Error in /predict')
            return jsonify({'error': 'internal server error'}), 500

    @app.route('/act', methods=['POST'])
    @serialized
    def act():
        if prediction_session['task_id'] is not None:
            return jsonify({'error': 'robot prediction session owns this service'}), 409
        try:
            data = request.get_json(silent=True)
            with Span("image.decode", "vla_input"):
                images = decode_views(data)
            text = data['text']
            global_gps = data['global_gps']
            compass = data['global_compass']
            import math
            for name, vector, length in (('global_gps', global_gps, 3), ('global_compass', compass, 4)):
                if (not isinstance(vector, list) or len(vector) != length or
                        any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
                            for v in vector)):
                    raise ValueError(name + ' must be a finite vector of length ' + str(length))
            if not any(compass):
                raise ValueError('global_compass cannot be zero')
            if not isinstance(text, str):
                raise ValueError('text must be a string')
            is_stuck = data['is_stuck']
            if not isinstance(is_stuck, bool):
                raise ValueError('is_stuck must be boolean')
            global_compass = quaternion.from_float_array(np.array(compass))
        except (ValueError, TypeError, KeyError) as exc:
            return jsonify({'error': str(exc)}), 400
        try:
            action, navigation = server.act(images, text, global_gps, global_compass, is_stuck)
            return jsonify([action, navigation])
        except Exception:
            logger.exception("Error in /act")
            return jsonify({"error": "internal server error"}), 500

    return app
