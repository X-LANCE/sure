#!/usr/bin/env python3
"""Resolve the host Docker CLI used by SURE onboard container packaging.

The implementation lives in ``sure/runtime/docker_runtime.py`` so onboard,
infer, and approve cannot drift apart again; this module only fixes the stage
name and keeps the historical entrypoint.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path
from typing import Callable

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sure.runtime.docker_runtime import (  # noqa: E402
    SHARED_DOCKER_BIN_ENV,
    STAGE_DOCKER_BIN_ENV,
    SYSTEM_DOCKER_CANDIDATES,
    DockerError,
    resolve_docker_runtime,
)


ONBOARD_DOCKER_BIN_ENV = STAGE_DOCKER_BIN_ENV["onboard"]


def resolve_docker_binary(
    *,
    which: Callable[[str], str | None] = shutil.which,
    repo_root: Path | None = None,
) -> str:
    return resolve_docker_runtime(
        "onboard",
        which=which,
        repo_root=repo_root if repo_root is not None else REPO_ROOT,
        candidates=SYSTEM_DOCKER_CANDIDATES,
    ).binary


def main() -> int:
    try:
        print(resolve_docker_binary())
    except (DockerError, ValueError) as exc:
        print(f"DOCKER_RUNTIME failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
