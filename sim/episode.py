"""Load the shared MP3D episode contract used by the virtual stack."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Episode:
    path: Path
    scene_cache: Path
    scene_textures: Path
    world_from_scene: tuple[float, ...]
    start_position: tuple[float, float, float]
    start_yaw: float

    @property
    def world_from_scene_argument(self) -> str:
        return ",".join(f"{value:.17g}" for value in self.world_from_scene)


def _finite_vector(value, length: int, name: str) -> tuple[float, ...]:
    if not isinstance(value, list) or len(value) != length:
        raise ValueError(f"{name} must contain {length} values")
    try:
        result = tuple(float(item) for item in value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must contain numbers") from error
    if not all(math.isfinite(item) for item in result):
        raise ValueError(f"{name} must contain finite values")
    return result


def load_episode_manifest(
        path: str | Path,
        *,
        verify_files: bool = True,
) -> Episode:
    manifest_path = Path(path).expanduser().resolve()
    try:
        document = json.loads(manifest_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read episode manifest: {manifest_path}") from error
    if not isinstance(document, dict):
        raise ValueError("episode manifest top level must be an object")
    if document.get("schema_version") != 1:
        raise ValueError("unsupported episode manifest version")
    if document.get("kind") != "mp3d_episode":
        raise ValueError("file is not an MP3D episode manifest")

    scene = document.get("scene")
    if not isinstance(scene, dict):
        raise ValueError("episode manifest has no scene object")
    cache_name = str(scene.get("cache") or "").strip()
    texture_name = str(scene.get("textures") or "").strip()
    if not cache_name or not texture_name:
        raise ValueError("episode manifest must name scene cache and textures")
    scene_cache = (manifest_path.parent / cache_name).resolve()
    scene_textures = (manifest_path.parent / texture_name).resolve()

    raw_matrix = document.get("world_from_scene")
    if not isinstance(raw_matrix, list) or len(raw_matrix) != 4:
        raise ValueError("world_from_scene must be a 4x4 matrix")
    matrix = tuple(
        value
        for row_index, row in enumerate(raw_matrix)
        for value in _finite_vector(
            row,
            4,
            f"world_from_scene[{row_index}]",
        )
    )
    world_from_scene = tuple(
        matrix[row * 4 + column]
        for row in range(3)
        for column in range(4)
    )

    start = document.get("start")
    if not isinstance(start, dict):
        raise ValueError("episode manifest has no start pose")
    start_position = _finite_vector(
        start.get("position"),
        3,
        "start.position",
    )
    try:
        start_yaw = float(start["yaw_rad"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("start.yaw_rad must be a finite number") from error
    if not math.isfinite(start_yaw):
        raise ValueError("start.yaw_rad must be a finite number")

    if verify_files:
        if not scene_cache.is_file():
            raise FileNotFoundError(scene_cache)
        if not scene_textures.is_file():
            raise FileNotFoundError(scene_textures)

    return Episode(
        path=manifest_path,
        scene_cache=scene_cache,
        scene_textures=scene_textures,
        world_from_scene=world_from_scene,
        start_position=start_position,
        start_yaw=start_yaw,
    )
