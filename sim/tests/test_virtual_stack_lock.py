import runpy
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

if find_spec("launch_ros") is None:
    raise unittest.SkipTest("Requires a sourced ROS 2 installation")


class VirtualStackLockTests(unittest.TestCase):
    def test_duplicate_stops_before_node_creation(self):
        root = Path(__file__).resolve().parents[1]
        setup = runpy.run_path(str(root / "launch/virtual_stack.launch.py"))["_launch_setup"]
        with tempfile.TemporaryDirectory(dir=root / "tests") as folder, \
                patch.object(Path, "glob", return_value=[]), patch.dict(
            setup.__globals__, {"SIM_ROOT": Path(folder), "get_package_share_directory": unittest.mock.Mock(
                side_effect=LookupError("before node creation")
            )}
        ):
            context = SimpleNamespace()
            with self.assertRaises(LookupError):
                setup(context)
            with context._scan_virtual_stack_lock:
                with self.assertRaisesRegex(RuntimeError, "stack is already running"):
                    setup(SimpleNamespace())
