import json
import tempfile
import unittest
import yaml
from pathlib import Path
import sys


SIM_ROOT = Path(__file__).resolve().parents[1]
if str(SIM_ROOT) not in sys.path:
    sys.path.insert(0, str(SIM_ROOT))

from episode import load_episode_manifest
from serve_gpu_cloud import build_command


def _manifest(start_yaw=1.0471975511965976):
    matrix = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, -0.4],
        [0.0, 0.0, 0.0, 1.0],
    ]
    return {
        "schema_version": 1,
        "kind": "mp3d_episode",
        "scene": {
            "cache": "scene.bin",
            "textures": "textures.bin",
        },
        "world_from_scene": matrix,
        "start": {
            "position": [0.0, 0.0, 0.0],
            "yaw_rad": start_yaw,
        },
    }


class EpisodeManifestTests(unittest.TestCase):
    def test_virtual_footprint_is_attached_to_planner(self):
        launch = SIM_ROOT / "launch" / "virtual_stack.launch.py"
        compile(launch.read_text(), str(launch), "exec")
        config = yaml.safe_load((SIM_ROOT / "config" / "virtual_runtime.yaml").read_text())
        params = config["scan_planner_node"]["ros__parameters"]
        offset = params["grid_map.double_cylinder_offset"]
        shift = params["grid_map.double_cylinder_shift"]
        self.assertAlmostEqual(shift + offset, .165)
        self.assertAlmostEqual(shift - offset, -.235)
        self.assertAlmostEqual(params["grid_map.double_cylinder_radius"], .215)

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        (self.root / "scene.bin").write_bytes(b"scene")
        (self.root / "textures.bin").write_bytes(b"textures")
        self.path = self.root / "episode.json"

    def write(self, document):
        self.path.write_text(json.dumps(document), encoding="utf-8")

    def test_loads_normalized_start_and_transform(self):
        self.write(_manifest())

        episode = load_episode_manifest(self.path)

        self.assertEqual(episode.start_position, (0.0, 0.0, 0.0))
        self.assertAlmostEqual(episode.start_yaw, 1.0471975511965976)
        self.assertEqual(episode.scene_cache, self.root / "scene.bin")
        self.assertEqual(episode.scene_textures, self.root / "textures.bin")
        self.assertEqual(
            episode.world_from_scene_argument,
            "1,0,0,0,0,1,0,0,0,0,1,-0.40000000000000002",
        )

    def test_rejects_non_finite_transform(self):
        document = _manifest()
        document["world_from_scene"][2][3] = float("nan")
        self.write(document)

        with self.assertRaisesRegex(ValueError, "finite"):
            load_episode_manifest(self.path)

    def test_rejects_missing_scene_cache(self):
        self.write(_manifest())
        (self.root / "scene.bin").unlink()

        with self.assertRaises(FileNotFoundError):
            load_episode_manifest(self.path)

    def test_cloud_server_command_reuses_manifest_paths_and_transform(self):
        self.write(_manifest())
        episode = load_episode_manifest(self.path)

        command = build_command(
            episode,
            server="/opt/sim/gpu_cloud_server",
            library="/opt/sim/libgpu_lidar.so",
            patterns="/opt/sim/patterns",
            socket="/run/sim/gpu_cloud.sock",
            device=6,
        )

        self.assertEqual(command[0], "/opt/sim/gpu_cloud_server")
        self.assertEqual(
            command[command.index("--scene") + 1],
            str(self.root / "scene.bin"),
        )
        self.assertEqual(
            command[command.index("--textures") + 1],
            str(self.root / "textures.bin"),
        )
        self.assertEqual(
            command[command.index("--world-from-scene") + 1],
            episode.world_from_scene_argument,
        )
        self.assertEqual(command[command.index("--device") + 1], "6")


if __name__ == "__main__":
    unittest.main()
