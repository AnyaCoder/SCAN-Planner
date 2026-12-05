"""Regress the FAST-LIO save buffer's OOM without ROS or a robot."""

import subprocess
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
PATCH = ROOT / "tools/patches/fast_lio_dense_map_save.patch"


@pytest.fixture(scope="module")
def buffer_runner(tmp_path_factory):
    work = tmp_path_factory.mktemp("fastlio_save_buffer")
    subprocess.run(
        ["git", "apply", "--include=include/voxel_save_buffer.hpp", str(PATCH)],
        cwd=work,
        check=True,
    )
    executable = work / "voxel_save_buffer_test"
    subprocess.run(
        [
            "g++", "-std=c++14", "-O2", "-Wall", "-Wextra", "-Werror",
            "-I", str(work / "include"),
            str(ROOT / "debug/tests/fastlio_voxel_save_buffer.cpp"),
            "-o", str(executable),
        ],
        check=True,
    )

    def run(mode):
        return subprocess.check_output([str(executable), mode], text=True, timeout=30)

    return run


def test_weighted_centroids_and_saving_does_not_clear_history(buffer_runner):
    lines = buffer_runner("centroids").splitlines()
    assert lines[0] == "1 3 3"
    points = sorted([list(map(float, line.split())) for line in lines[1:]])
    assert points[0] == pytest.approx([-0.025, 0.002, 0.003, 15])
    assert points[1] == pytest.approx(
        [
            (0.001 * 100 + 0.041) / 101,
            (0.002 * 100 + 0.042) / 101,
            (0.003 * 100 + 0.043) / 101,
            2,
        ],
        rel=1e-5,
    )
    assert points[2] == pytest.approx([0.0515, 0.002, 0.003, 35])


def test_ten_minutes_of_repeated_scans_do_not_grow_storage(buffer_runner):
    initial, final, before, after = map(int, buffer_runner("repeat").split())
    assert initial == final == 2000
    assert 0 < before <= after
    assert after - before < 4 * 1024 * 1024


def test_invalid_coordinates_do_not_enter_the_save_buffer(buffer_runner):
    assert buffer_runner("invalid").strip() == "0 4"
