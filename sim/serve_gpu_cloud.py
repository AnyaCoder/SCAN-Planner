#!/usr/bin/env python3
"""Start the host GPU cloud service from a shared episode manifest."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from episode import Episode, load_episode_manifest


def build_command(
        episode: Episode,
        *,
        server: str | Path,
        library: str | Path,
        patterns: str | Path,
        socket: str | Path,
        device: int,
) -> list[str]:
    device_id = int(device)
    if device_id < 0:
        raise ValueError("device must be non-negative")
    return [
        str(server),
        "--lib",
        str(library),
        "--scene",
        str(episode.scene_cache),
        "--textures",
        str(episode.scene_textures),
        "--patterns",
        str(patterns),
        "--socket",
        str(socket),
        "--device",
        str(device_id),
        "--world-from-scene",
        episode.world_from_scene_argument,
    ]


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(
        description="Start the CUDA cloud server for one MP3D episode",
    )
    parser.add_argument("--episode", required=True)
    parser.add_argument("--server", required=True)
    parser.add_argument("--library", required=True)
    parser.add_argument("--patterns", required=True)
    parser.add_argument("--socket", required=True)
    parser.add_argument("--device", type=int, default=0)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    arguments = parse_arguments(argv)
    episode = load_episode_manifest(arguments.episode)
    command = build_command(
        episode,
        server=arguments.server,
        library=arguments.library,
        patterns=arguments.patterns,
        socket=arguments.socket,
        device=arguments.device,
    )
    os.execv(command[0], command)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
