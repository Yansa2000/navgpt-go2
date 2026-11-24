"""Backend regressions; no GPU or Habitat install required for the unit tests.

Run in both the Habitat-GS and Planner environments to cover their dependencies:
    python -m unittest discover -s tests -v
"""

import json
import math
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from navgpt.environment.datasets import check_dataset
from navgpt.environment.scenes import navmesh_path, validate_scene_backend, load_gaussian_transform
from navgpt.settings import Settings, SettingsError


class ScenePathsTest(unittest.TestCase):
    def test_dense_gt_can_be_explicitly_disabled_but_missing_configured_gt_is_an_error(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            episodes = root / "episodes.json"
            episodes.write_text(json.dumps({"episodes": [{
                "episode_id": "custom", "scene_id": "scene.glb",
                "start_position": [0, 0, 0], "start_rotation": [0, 0, 0, 1],
                "goals": [{"position": [0, 0, 0]}],
                "instruction": {"instruction_text": "Patrol the lawn and return."},
            }]}))
            (root / "scene.glb").touch()
            (root / "scene.navmesh").touch()
            options = dict(dataset="r2r", data_root=None, scene_root=root, episodes_file=episodes)
            with self.assertRaisesRegex(ValueError, "Dense GT covers"):
                check_dataset(**options)
            report = check_dataset(**options, require_dense_gt=False)
            self.assertEqual(report["episode_count"], 1)
            self.assertEqual(report["gt_covered"], 0)
            with self.assertRaises(FileNotFoundError):
                check_dataset(**options, require_dense_gt=False, gt_file=root / "missing.json")

    def test_compound_suffixes_and_mesh_compatibility(self):
        for asset in ("scene.gs.ply", "scene.3dgs.ply", "scene.mesh.ply",
                      "scene.glb", "scene.ply"):
            with self.subTest(asset=asset):
                self.assertEqual(navmesh_path("root/" + asset), Path("root/scene.navmesh"))

    def test_gaussians_require_explicit_backend(self):
        with self.assertRaisesRegex(ValueError, "requires environment.backend"):
            validate_scene_backend("scene.gs.ply", "habitat")
        validate_scene_backend("scene.glb", "habitat")
        validate_scene_backend("scene.3dgs.ply", "habitat_gs")

    def test_dataset_checker_uses_gs_navmesh_names(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            episodes = root / "episodes.json"
            episodes.write_text(json.dumps({"episodes": [{
                "episode_id": "scene_0", "scene_id": "scene.gs.ply",
                "start_position": [0, 0, 0], "start_rotation": [0, 0, 0, 1],
                "goals": [{"position": [1, 0, 0]}],
                "instruction": {"instruction_text": "Walk forward."},
            }]}))
            gt = root / "gt.json"
            gt.write_text(json.dumps({"scene_0": {"locations": [[0, 0, 0], [1, 0, 0]]}}))
            (root / "scene.gs.ply").touch()
            navmesh = root / "scene.navmesh"
            navmesh.touch()
            options = dict(dataset="r2r", data_root=None, scene_root=root,
                           episodes_file=episodes, gt_file=gt, backend="habitat_gs")
            self.assertEqual(check_dataset(**options)["episode_count"], 1)
            navmesh.unlink()
            with self.assertRaisesRegex(ValueError, "scene.navmesh"):
                check_dataset(**options)


class SettingsTest(unittest.TestCase):
    def test_dense_gt_policy_is_explicit_and_boolean(self):
        settings = self.settings({})
        self.assertTrue(settings.environment_options()["config"]["require_dense_gt"])
        settings.data["dataset"]["require_dense_gt"] = False
        self.assertFalse(settings.environment_options()["config"]["require_dense_gt"])
        self.assertFalse(settings.run_config().require_dense_gt)
        settings.data["dataset"]["require_dense_gt"] = "false"
        with self.assertRaises(SettingsError):
            settings.environment_options()

    def settings(self, environment):
        return Settings(Path("experiment.yaml"), {
            "dataset": {"episodes_file": "/tasks/episodes.json"},
            "environment": environment,
        }, {"data": {"scenes": "/scenes"}})

    def test_existing_mesh_configs_default_to_habitat(self):
        options = self.settings({}).environment_options()
        self.assertEqual(options["backend"], "habitat")
        self.assertIsNone(options["scene_dataset_config"])

    def test_independent_scene_root_and_transform(self):
        options = self.settings({"scene_root": "/other/scenes", "gaussian_transform": "/other/G_to_H.json"}).environment_options()
        self.assertEqual(options["scene_root"], "/other/scenes")
        self.assertEqual(options["config"]["gaussian_transform"], "/other/G_to_H.json")

    @unittest.skipUnless(find_spec("numpy"), "requires numpy")
    def test_transform_rejects_reflection_shear_and_wrong_direction(self):
        with tempfile.TemporaryDirectory() as directory:
            import numpy as np
            path = Path(directory) / "transform.json"
            matrix = np.eye(4); matrix[:3, 3] = [2, 3, 4]
            def write(value, source="G", target="H"):
                path.write_text(json.dumps({"source": source, "target": target, "matrix": value.tolist()}))
            write(matrix)
            self.assertTrue(np.allclose(load_gaussian_transform(path), matrix))
            for invalid in (np.diag([-1, 1, 1, 1]), np.diag([1, 2, 1, 1]), np.zeros((4, 4))):
                write(invalid)
                with self.assertRaises(ValueError):
                    load_gaussian_transform(path)
            write(matrix, "H", "G")
            with self.assertRaisesRegex(ValueError, "source G"):
                load_gaussian_transform(path)

    def test_camera_height_is_forwarded_without_changing_default(self):
        self.assertNotIn("camera_height", self.settings({}).environment_options()["config"])
        self.assertEqual(self.settings({"camera_height": 0.8}).environment_options()["config"]["camera_height"], 0.8)
        for value in (0, -1, True, "1.0", float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaises(SettingsError):
                self.settings({"camera_height": value}).environment_options()

    def test_custom_episode_and_gt_aliases_need_no_r2r_root(self):
        settings = self.settings({})
        settings.data["dataset"].update(episodes_file="custom", ground_truth_file="custom_gt")
        settings.paths["episodes"] = {"custom": "/tasks/custom.json", "custom_gt": "/tasks/gt.json"}
        options = settings.environment_options()
        self.assertIsNone(options["data_root"])
        self.assertEqual(options["episodes_file"], "/tasks/custom.json")
        self.assertEqual(options["gt_file"], "/tasks/gt.json")

    def test_gs_config_path_alias_is_passed_to_service(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "val.scene_dataset_config.json"
            config.write_text("{}")
            settings = self.settings({"backend": "habitat_gs", "scene_dataset_config": "gs"})
            settings.paths["data"]["gs"] = str(config)
            options = settings.environment_options()
            self.assertEqual(options["backend"], "habitat_gs")
            self.assertEqual(options["scene_dataset_config"], str(config))

    def test_bad_backend_and_missing_scene_config_fail_early(self):
        for options in ({"backend": "typo"},
                        {"backend": "habitat_gs", "scene_dataset_config": "/missing/gs.json"}):
            with self.subTest(options=options), self.assertRaises(SettingsError):
                self.settings(options).environment_options()


@unittest.skipUnless(find_spec("numpy"), "Sensor rig tests require numpy (Environment Python)")
class SceneLoadingTest(unittest.TestCase):
    def load_scene(self, modern=True, asset="scene.gs.ply", navmesh=True, loaded=True,
                   backend="habitat_gs", gs_support=True):
        from navgpt.environment.r2r import DEFAULTS, R2RCEEnv

        class LegacySensor:
            def __init__(self):
                self.parameters = {}

        class CameraSensor:
            pass

        class SimulatorConfig:
            if gs_support:
                gaussian_time = 0.0

        pathfinder = Mock(is_loaded=loaded)
        pathfinder.load_nav_mesh.return_value = loaded
        sim = Mock(pathfinder=pathfinder)
        habitat = SimpleNamespace(
            SimulatorConfiguration=SimulatorConfig, SensorSpec=LegacySensor,
            SensorType=SimpleNamespace(COLOR="color", DEPTH="depth"),
            Simulator=Mock(return_value=sim),
            Configuration=lambda config, agents: SimpleNamespace(sim_cfg=config, agents=agents),
            agent=SimpleNamespace(AgentConfiguration=SimpleNamespace,
                                  ActionSpec=lambda name, actuation: (name, actuation),
                                  ActuationSpec=lambda **kw: kw),
        )
        if modern:
            habitat.CameraSensorSpec = CameraSensor
        env = R2RCEEnv.__new__(R2RCEEnv)
        env.backend, env.blind = backend, False
        env.scene_dataset_config = "/scenes/val.scene_dataset_config.json"
        env._scene_path, env._pathfinder, env._sim = None, None, None
        env.config = dict(DEFAULTS)
        self.env, self.habitat, self.sim = env, habitat, sim
        with tempfile.TemporaryDirectory() as directory:
            scene = Path(directory) / asset
            if navmesh:
                navmesh_path(scene).touch()
            with patch.dict("sys.modules", {"habitat_sim": habitat}):
                env._open_scene(str(scene))
        return habitat.Simulator.call_args.args[0]

    def test_gs_sensor_rig_and_scene_dataset(self):
        configuration = self.load_scene()
        self.assertEqual(configuration.sim_cfg.scene_dataset_config_file,
                         self.env.scene_dataset_config)
        self.assertIsNone(configuration.sim_cfg.navmesh_settings)
        self.assertFalse(configuration.sim_cfg.gaussian_auto_play)
        sensors = configuration.agents[0].sensor_specifications
        self.assertEqual(len(sensors), 9)
        self.assertEqual(sensors[0].uuid, "rgb")
        self.assertEqual(sensors[0].hfov, 90.0)
        for cam in range(4):
            rgb, depth = sensors[1 + cam * 2:3 + cam * 2]
            self.assertEqual(rgb.uuid, "pano_rgb_" + str(cam))
            self.assertEqual(depth.uuid, "pano_depth_" + str(cam))
            self.assertEqual(depth.channels, 1)
            self.assertEqual(depth.hfov, 120.0)
            self.assertAlmostEqual(depth.orientation[1], cam * math.pi / 2)

    def test_legacy_mesh_sensor_api_still_works(self):
        configuration = self.load_scene(modern=False, asset="scene.glb", backend="habitat")
        sensors = configuration.agents[0].sensor_specifications
        self.assertEqual(sensors[0].parameters["hfov"], "90.0")
        self.assertEqual(sensors[2].parameters["hfov"], "120.0")
        self.assertFalse(hasattr(configuration.sim_cfg, "navmesh_settings"))

    def test_missing_gs_navmesh_never_constructs_simulator(self):
        with self.assertRaisesRegex(FileNotFoundError, "prebuilt navmesh"):
            self.load_scene(navmesh=False)
        self.habitat.Simulator.assert_not_called()

    def test_stock_habitat_cannot_masquerade_as_gs_backend(self):
        with self.assertRaisesRegex(RuntimeError, "no GS support"):
            self.load_scene(gs_support=False)
        self.habitat.Simulator.assert_not_called()

    def test_unloadable_navmesh_closes_simulator(self):
        with self.assertRaisesRegex(RuntimeError, "failed to load navmesh"):
            self.load_scene(loaded=False)
        self.sim.close.assert_called_once()
        self.assertIsNone(self.env._sim)

    @unittest.skipUnless(find_spec("quaternion"), "requires quaternion")
    def test_render_maps_camera_and_restores_navigation_pose_on_error(self):
        import numpy as np
        import quaternion
        from navgpt.environment.r2r import R2RCEEnv
        state = SimpleNamespace(position=np.array([12., 4., -6.]), rotation=np.quaternion(1, 0, 0, 0))
        agent = Mock(); agent.get_state.return_value = state
        env = R2RCEEnv.__new__(R2RCEEnv)
        env._gaussian_transform = np.array([[0., 0., 2., 10.], [0., 2., 0., 2.], [-2., 0., 0., -4.], [0., 0., 0., 1.]])
        env._sim = Mock(); env._sim.get_agent.return_value = agent
        env._sim.get_sensor_observations.return_value = {'pano_depth_0': np.ones((2, 2)), 'rgb': np.zeros((2, 2, 3), dtype=np.uint8)}
        with patch.dict('sys.modules', {'habitat_sim': SimpleNamespace(AgentState=SimpleNamespace)}):
            observed = env._sensor_observations()
            camera = agent.set_state.call_args_list[0].args[0]
            self.assertTrue(np.allclose(camera.position, [1, 1, 1]))
            self.assertTrue(np.allclose(env._gaussian_transform[:3, :3] / 2 @ quaternion.as_rotation_matrix(camera.rotation), np.eye(3)))
            self.assertTrue(np.allclose(observed['pano_depth_0'], 2))
            self.assertIs(agent.set_state.call_args.args[0], state)
            env._sim.get_sensor_observations.side_effect = RuntimeError('render failed')
            with self.assertRaisesRegex(RuntimeError, 'render failed'):
                env._sensor_observations()
            self.assertIs(agent.set_state.call_args.args[0], state)


@unittest.skipUnless(find_spec("requests"), "Launch tests require requests (Planner Python)")
class ServiceReuseTest(unittest.TestCase):
    def test_reuse_checks_backend_and_scene_dataset(self):
        from navgpt.launch import _environment_mismatch

        options = dict(dataset="r2r", split="custom", interface="standard", config={},
                       episodes_file=None, backend="habitat_gs", scene_root="/scenes",
                       scene_dataset_config="/scenes/val.json")
        health = dict(dataset="r2r", split="custom", interface_variant="standard",
                      backend="habitat_gs", scene_root="/scenes",
                      scene_dataset_config="/scenes/val.json")
        self.assertIsNone(_environment_mismatch(health, options))
        self.assertIn("backend", _environment_mismatch(dict(health, backend="habitat"), options))
        self.assertIn("scene_dataset_config", _environment_mismatch(
            dict(health, scene_dataset_config="/scenes/train.json"), options))


if __name__ == "__main__":
    unittest.main()
