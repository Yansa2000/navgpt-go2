import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import yaml
from scripts import rename_scene_configs as migration


class MigrationTest(unittest.TestCase):
    def test_profiles_use_direct_episode_paths_and_keep_historical_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            configs = root / 'configs/experiments/vln'
            configs.mkdir(parents=True)
            (root / 'docs').mkdir()
            paths = root / 'configs/paths.yaml'
            paths.write_text(yaml.safe_dump({'data': {'scenes': '/assets'}, 'episodes': {
                'outdoor_custom': '/episodes', 'outdoor_custom_gt': '/gt', 'other': '/other'}}))
            for old in migration.MAPPING:
                (configs / (old + '.yaml')).write_text(yaml.safe_dump({
                    'name': old, 'dataset': {'episodes_file': '/episodes', 'ground_truth_file': '/gt'}}))
            historical = root / 'outputs/scene56_long_patrol_qwen/summary.json'
            historical.parent.mkdir(parents=True)
            historical.write_text('{"historical": true}')
            with patch.object(migration, 'ROOT', root), patch.object(migration, 'active_scene56', return_value=[]):
                migration.migrate()
            self.assertEqual(len(list(configs.glob('*.yaml'))), 6)
            data = yaml.safe_load((configs / 'scene58_qwen.yaml').read_text())
            self.assertEqual(data['name'], 'scene58_qwen')
            self.assertEqual(data['dataset']['episodes_file'], str(root / 'data/tasks/scene58_episodes.json'))
            self.assertEqual(yaml.safe_load(paths.read_text())['episodes'], {'other': '/other'})
            self.assertEqual(historical.read_text(), '{"historical": true}')

    def test_running_scene56_prevents_any_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            configs = root / 'configs/experiments/vln'
            configs.mkdir(parents=True)
            for old in migration.MAPPING:
                (configs / (old + '.yaml')).write_text('dataset: {}\n')
            with patch.object(migration, 'ROOT', root), patch.object(migration, 'active_scene56', return_value=[123]):
                with self.assertRaisesRegex(RuntimeError, 'scene56 planner'):
                    migration.migrate()
            self.assertEqual(set(p.stem for p in configs.glob('*.yaml')), set(migration.MAPPING))
