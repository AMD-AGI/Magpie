###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""TraceLens-ready runtime images, built by TraceLens's ``tracelens_patch apply``."""

from __future__ import annotations

import fcntl
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, Optional

from . import tracelens_layer
from .config import BenchmarkConfig
from .tracelens_layer import CONTAINER_CHECKOUT, IMAGE_RECEIPT, TOOL_DIR_NAME

logger = logging.getLogger(__name__)

TRACELENS_REPO_URL = "https://github.com/AMD-AGI/TraceLens.git"
TRACELENS_GIT_TIMEOUT_SECONDS = 300
_SYNCED: Dict[tuple, "TraceLensCheckout"] = {}

TRACELENS_LABEL = "org.opencontainers.image.tracelens"
EXTENSION_SHA256_LABEL = "org.opencontainers.image.tracelens-extension.sha256"

TRACELENS_RUNTIME_DOCKERFILE = f"""\
ARG BASE_IMAGE
FROM ${{BASE_IMAGE}}
ARG FRAMEWORK
ARG TRACELENS_COMMIT
ARG BASE_IMAGE_ID
COPY . {CONTAINER_CHECKOUT}
RUN cd {CONTAINER_CHECKOUT} \\
    && TRACELENS_COMMIT="${{TRACELENS_COMMIT}}" python3 -m {TOOL_DIR_NAME} \\
        apply --framework "${{FRAMEWORK}}" --mode in-place --receipt {IMAGE_RECEIPT} \\
    && cd / \\
    && python3 -m pip install --no-cache-dir {CONTAINER_CHECKOUT} \\
    && rm -rf {CONTAINER_CHECKOUT}
LABEL {TRACELENS_LABEL}.commit=${{TRACELENS_COMMIT}} \\
      {TRACELENS_LABEL}.framework=${{FRAMEWORK}} \\
      {TRACELENS_LABEL}.base-image-id=${{BASE_IMAGE_ID}}
WORKDIR /workspace
"""


@dataclass(frozen=True)
class TraceLensCheckout:
    """A TraceLens source checkout and the commit that identifies it."""

    path: Path
    commit: str
    source: str

    @property
    def tool(self) -> Path:
        return self.path / TOOL_DIR_NAME

    def to_dict(self) -> Dict[str, str]:
        return {
            "tracelens_repo_path": str(self.path),
            "tracelens_commit": self.commit,
            "tracelens_source": self.source,
            "tracelens_tool": str(self.tool),
        }


def _has_tool(path: Path) -> bool:
    return (path / TOOL_DIR_NAME / "__main__.py").is_file()


def _git(path: Path, *args: str, check: bool = True) -> str:
    try:
        proc = subprocess.run(
            ["git", "-C", str(path), *args],
            capture_output=True,
            text=True,
            timeout=TRACELENS_GIT_TIMEOUT_SECONDS,
            check=False,
        )
    except FileNotFoundError as exc:
        raise RuntimeError("git is not installed or not on PATH") from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"git {' '.join(args)} timed out in {path}") from exc
    if check and proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"git {' '.join(args)} failed in {path}: {detail}")
    return proc.stdout.strip() if proc.returncode == 0 else ""


def _checkout_identity(path: Path) -> str:
    """HEAD, plus a digest of local changes so edited checkouts get new images."""
    head = _git(path, "rev-parse", "HEAD", check=False)
    if not head:
        return "unversioned-" + _tree_digest(path / TOOL_DIR_NAME)
    status = _git(path, "status", "--porcelain", "--untracked-files=all", check=False)
    if not status:
        return head
    digest = hashlib.sha256(status.encode())
    digest.update(_git(path, "diff", "HEAD", "--binary", check=False).encode())
    for line in status.splitlines():
        if line.startswith("??"):
            untracked = path / line[3:]
            if untracked.is_file():
                digest.update(untracked.read_bytes())
    return f"{head}-dirty-{digest.hexdigest()[:12]}"


def _tree_digest(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts:
            digest.update(str(path.relative_to(root)).encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def _tracelens_cache_path() -> Path:
    cache_root = Path(
        os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")
    ).expanduser()
    return cache_root / "magpie" / "TraceLens"


@contextmanager
def _locked(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_name(path.name + ".lock"), "w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _cached_ref(ref: str) -> str:
    return "refs/magpie/" + hashlib.sha256(ref.encode()).hexdigest()[:16]


def _fetch_commit(cache_path: Path, ref: str) -> str:
    """Fetch ``ref`` into the cached clone; offline, reuse its last fetched commit."""
    repo_url = os.environ.get("TRACELENS_REPO_URL", TRACELENS_REPO_URL)
    if not (cache_path / ".git").exists():
        if cache_path.exists() and any(cache_path.iterdir()):
            raise RuntimeError(
                f"TraceLens cache path exists but is not a git checkout: {cache_path}. "
                "Remove it, or set profiler.tracelens.tracelens_repo_path."
            )
        cache_path.mkdir(parents=True, exist_ok=True)
        _git(cache_path, "init", "--quiet")
        _git(cache_path, "remote", "add", "origin", repo_url)
    logger.info("Fetching TraceLens %s from %s", ref, repo_url)
    try:
        _git(cache_path, "fetch", "--quiet", "--depth", "1", "origin", ref)
    except RuntimeError as exc:
        cached = _git(
            cache_path,
            "rev-parse",
            "--verify",
            "--quiet",
            _cached_ref(ref) + "^{commit}",
            check=False,
        )
        if cached:
            logger.warning(
                "Using the cached TraceLens %s (%s): %s", ref, cached[:12], exc
            )
            return cached
        raise RuntimeError(f"Cannot fetch TraceLens {ref!r}: {exc}") from exc
    commit = _git(cache_path, "rev-parse", "FETCH_HEAD^{commit}")
    _git(cache_path, "update-ref", _cached_ref(ref), commit)
    return commit


def _commit_checkout(cache_path: Path, commit: str) -> Path:
    """A worktree of ``commit`` that nothing ever checks anything else out into."""
    path = cache_path.parent / f"{cache_path.name}-commits" / commit
    if not path.is_dir():
        partial = path.with_name(commit + ".partial")
        shutil.rmtree(partial, ignore_errors=True)
        _git(cache_path, "worktree", "prune")
        partial.parent.mkdir(parents=True, exist_ok=True)
        _git(cache_path, "worktree", "add", "--quiet", "--detach", str(partial), commit)
        _git(cache_path, "worktree", "move", str(partial), str(path))
    return path.resolve()


def resolve_tracelens_checkout(
    configured_path: Optional[str] = None,
    ref: str = "main",
) -> TraceLensCheckout:
    """An explicit or $TRACELENS_REPO_PATH checkout, else a cached clone at ``ref``."""
    candidates = [Path(configured_path).expanduser()] if configured_path else []
    for env_key in ("TRACELENS_REPO_PATH", "TRACELENS_PATH"):
        if os.environ.get(env_key):
            candidates.append(Path(os.environ[env_key]).expanduser())
    for candidate in candidates:
        if _has_tool(candidate):
            path = candidate.resolve()
            return TraceLensCheckout(path, _checkout_identity(path), "configured")
    if candidates:
        configured = ", ".join(str(path) for path in candidates)
        raise RuntimeError(
            f"The configured TraceLens checkout has no {TOOL_DIR_NAME}/: {configured}. "
            "Use a TraceLens checkout that includes the tool, or unset it to let "
            "Magpie clone profiler.tracelens.tracelens_ref."
        )

    cache_path = _tracelens_cache_path()
    key = (str(cache_path), ref)
    if key in _SYNCED and _has_tool(_SYNCED[key].path):
        return _SYNCED[key]
    with _locked(cache_path):
        commit = _fetch_commit(cache_path, ref)
        path = _commit_checkout(cache_path, commit)
    if not _has_tool(path):
        raise RuntimeError(
            f"TraceLens {ref!r} has no {TOOL_DIR_NAME}/. Set "
            "profiler.tracelens.tracelens_ref to a TraceLens branch or commit "
            "that includes it, or set tracelens_repo_path."
        )
    _SYNCED[key] = TraceLensCheckout(path, commit, f"cache@{ref}")
    return _SYNCED[key]


def derive_tracelens_image_tag(framework: str, base_image_id: str, tracelens_commit: str) -> str:
    """Tag a derived image by what it is built from, not by framework version."""
    digest = hashlib.sha256(
        "\n".join((framework, base_image_id, tracelens_commit)).encode()
    ).hexdigest()[:16]
    return f"magpie-tracelens-{framework}:{digest}"


def inspect_tracelens_extension_wheel(wheel_path: Path) -> Dict[str, str]:
    """Validate a TraceLens extension wheel and infer its import module."""
    wheel_path = wheel_path.expanduser().resolve()
    if not wheel_path.is_file():
        raise FileNotFoundError(
            f"TraceLens extension wheel not found: {wheel_path}"
        )
    if wheel_path.suffix.lower() != ".whl":
        raise ValueError(
            "TraceLens extension_wheel_path must point to a .whl file, "
            f"got: {wheel_path}"
        )

    digest = hashlib.sha256()
    with wheel_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)

    try:
        with zipfile.ZipFile(wheel_path) as wheel:
            candidates = set()
            for member in wheel.namelist():
                parts = tuple(part for part in member.split("/") if part)
                if len(parts) < 5:
                    continue
                if parts[1:4] != ("Agent", "Analysis", "utils"):
                    continue
                if parts[4] == "agent_extension.py" or parts[4] == "arch":
                    candidates.add(parts[0])
    except zipfile.BadZipFile as exc:
        raise ValueError(
            f"Invalid TraceLens extension wheel: {wheel_path}"
        ) from exc

    if len(candidates) != 1:
        found = ", ".join(sorted(candidates)) or "none"
        raise ValueError(
            "TraceLens extension wheel must contain exactly one top-level "
            "extension package with Agent/Analysis/utils/agent_extension.py "
            "or Agent/Analysis/utils/arch/. "
            f"Found candidates: {found}"
        )

    module = next(iter(candidates))
    if not all(part.isidentifier() for part in module.split(".")):
        raise ValueError(
            f"Invalid TraceLens extension import module inferred from wheel: {module}"
        )

    staged_name = re.sub(r"\s+\d+(?=\.whl$)", "", wheel_path.name)
    if " " in staged_name:
        raise ValueError(
            "TraceLens extension wheel filename contains unsupported spaces. "
            "Rename it to its original PEP 427 wheel filename."
        )

    return {
        "path": str(wheel_path),
        "filename": staged_name,
        "module": module,
        "sha256": digest.hexdigest(),
    }


def derive_tracelens_extension_image_tag(
    base_image: str,
    wheel_sha256: str,
) -> str:
    """Append a content-addressed extension suffix to a Docker image tag."""
    suffix = f"ext-{wheel_sha256[:12]}"
    last_slash = base_image.rfind("/")
    last_colon = base_image.rfind(":")
    if last_colon > last_slash:
        return f"{base_image}-{suffix}"
    return f"{base_image}:{suffix}"


def _build_extension_overlay_image(
    base_image: str,
    derived_image: str,
    extension: Dict[str, str],
) -> list[str]:
    """Install a local TraceLens extension wheel as a final Docker layer."""
    staged_name = extension["filename"]
    module = extension["module"]
    wheel_sha256 = extension["sha256"]
    arch_check = (
        "import TraceLens.Agent.Analysis.utils.arch_utils as a; "
        "print(a.list_platforms())"
    )
    dockerfile = f"""\
ARG BASE_IMAGE
FROM ${{BASE_IMAGE}}
COPY {staged_name} /tmp/{staged_name}
RUN python3 -m pip install --no-cache-dir --no-deps /tmp/{staged_name} \\
    && rm -f /tmp/{staged_name}
ENV TL_EXTENSION={module}
LABEL org.opencontainers.image.tracelens-extension.module={module}
LABEL {EXTENSION_SHA256_LABEL}={wheel_sha256}
RUN python3 -c "import importlib; importlib.import_module('{module}')" \\
    && TL_EXTENSION={module} python3 -c "{arch_check}"
WORKDIR /workspace
"""

    with tempfile.TemporaryDirectory(
        prefix="magpie-tracelens-extension-"
    ) as temp_dir:
        build_context = Path(temp_dir)
        shutil.copy2(extension["path"], build_context / staged_name)
        (build_context / "Dockerfile").write_text(dockerfile, encoding="utf-8")
        cmd = [
            "docker",
            "build",
            "--build-arg",
            f"BASE_IMAGE={base_image}",
            "-t",
            derived_image,
            str(build_context),
        ]
        proc = subprocess.run(
            cmd,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )

    if proc.returncode != 0:
        tail = (proc.stdout or "")[-4000:]
        raise RuntimeError(
            "TraceLens extension image build failed with exit code "
            f"{proc.returncode}. Image: {derived_image}\n{tail}"
        )
    return cmd


def docker_image_exists(image_tag: str) -> bool:
    """Return True when Docker can inspect the image tag locally."""
    proc = subprocess.run(
        ["docker", "image", "inspect", image_tag],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    return proc.returncode == 0


def docker_image_id(image: str) -> str:
    """The local image ID, pulling the image first when it is not present."""

    def inspect() -> Optional[str]:
        proc = subprocess.run(
            ["docker", "image", "inspect", "--format", "{{.Id}}", image],
            capture_output=True,
            text=True,
        )
        return proc.stdout.strip() if proc.returncode == 0 else None

    image_id = inspect()
    if image_id:
        return image_id
    logger.info("Pulling %s", image)
    pulled = subprocess.run(["docker", "pull", image], capture_output=True, text=True)
    image_id = inspect()
    if not image_id:
        detail = (pulled.stderr or pulled.stdout or "").strip()[-2000:]
        raise RuntimeError(f"Docker image {image!r} is not available: {detail}")
    return image_id


def docker_image_labels(image: str) -> Dict[str, str]:
    proc = subprocess.run(
        ["docker", "image", "inspect", "--format", "{{json .Config.Labels}}", image],
        capture_output=True,
        text=True,
    )
    try:
        labels = json.loads(proc.stdout) if proc.returncode == 0 else None
    except ValueError:
        labels = None
    return labels if isinstance(labels, dict) else {}


def read_image_receipt(image: str) -> Optional[Dict[str, Any]]:
    try:
        proc = subprocess.run(
            ["docker", "run", "--rm", "--network", "none", "--entrypoint", "cat"]
            + [image, IMAGE_RECEIPT],
            capture_output=True,
            text=True,
            timeout=TRACELENS_GIT_TIMEOUT_SECONDS,
        )
        receipt = json.loads(proc.stdout) if proc.returncode == 0 else None
    except (subprocess.TimeoutExpired, ValueError):
        receipt = None
    return receipt if isinstance(receipt, dict) else None


def _runtime_labels(framework: str, base_image_id: str, commit: str) -> Dict[str, str]:
    return {
        f"{TRACELENS_LABEL}.commit": commit,
        f"{TRACELENS_LABEL}.framework": framework,
        f"{TRACELENS_LABEL}.base-image-id": base_image_id,
    }


def _reusable_image(image: str, labels: Dict[str, str], result: Dict[str, Any]) -> bool:
    """True when ``image`` exists, carries ``labels`` and has a usable receipt."""
    if not docker_image_exists(image):
        return False
    actual = docker_image_labels(image)
    stale = next(
        (
            f"{image} has {name}={actual.get(name)!r}, expected {value!r}"
            for name, value in labels.items()
            if actual.get(name) != value
        ),
        None,
    )
    if stale is None:
        receipt = read_image_receipt(image) or {}
        if receipt.get("kind") != "tracelens_patch.receipt":
            stale = f"{image} has no TraceLens receipt at {IMAGE_RECEIPT}"
        else:
            available = receipt.get("available")
            try:
                tracelens_layer.select(
                    receipt, available if isinstance(available, dict) else ()
                )
            except tracelens_layer.TraceLensToolError as exc:
                stale = f"{image} has an unusable TraceLens receipt: {exc}"
    if stale is None:
        return True
    logger.warning("Rebuilding a stale TraceLens image: %s", stale)
    result.setdefault("stale_images", []).append(stale)
    return False


def _build_runtime_image(
    framework: str,
    base_image: str,
    base_image_id: str,
    derived_image: str,
    checkout: TraceLensCheckout,
) -> list[str]:
    cmd = [
        "docker",
        "build",
        "-f",
        "-",
        "--build-arg",
        f"BASE_IMAGE={base_image}",
        "--build-arg",
        f"FRAMEWORK={framework}",
        "--build-arg",
        f"TRACELENS_COMMIT={checkout.commit}",
        "--build-arg",
        f"BASE_IMAGE_ID={base_image_id}",
        "-t",
        derived_image,
        str(checkout.path),
    ]
    logger.info(
        "Building TraceLens-ready %s image from %s as %s (TraceLens %s)",
        framework,
        base_image,
        derived_image,
        checkout.commit[:12],
    )
    proc = subprocess.run(
        cmd,
        input=TRACELENS_RUNTIME_DOCKERFILE,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    if proc.returncode != 0:
        tail = (proc.stdout or "")[-4000:]
        raise RuntimeError(
            "TraceLens runtime image build failed with exit code "
            f"{proc.returncode}. Command: {' '.join(cmd)}\n{tail}"
        )
    return cmd


def prepare_tracelens_runtime_image(
    config: BenchmarkConfig,
    base_image: str,
) -> Dict[str, Any]:
    """Ensure the Docker runtime image is TraceLens-ready when requested."""
    tl_config = config.profiler.tracelens
    result: Dict[str, Any] = {
        "enabled": bool(
            tl_config.enabled and (tl_config.is_inference_mode or config.is_agentx)
        ),
        "auto_patch_runtime": tl_config.patches(config.run_mode),
        "framework": config.framework,
        "base_image": base_image,
        "image": base_image,
        "built": False,
        "skipped": True,
    }

    if not result["enabled"]:
        result["reason"] = "TraceLens runtime preparation is not enabled"
        return result

    if config.is_local or config.is_ray:
        result["reason"] = (
            f"run_mode={config.run_mode} does not use Docker image patching"
        )
        return result

    if not tl_config.patches(config.run_mode):
        result["reason"] = "auto_patch_runtime=false"
        return result

    checkout = resolve_tracelens_checkout(
        tl_config.tracelens_repo_path, tl_config.tracelens_ref
    )
    result.update(checkout.to_dict())

    extension: Optional[Dict[str, str]] = None
    if tl_config.extension_wheel_path:
        extension = inspect_tracelens_extension_wheel(
            Path(tl_config.extension_wheel_path)
        )
        result.update(
            {
                "extension_wheel_name": extension["filename"],
                "extension_wheel_sha256": extension["sha256"],
                "extension_module": extension["module"],
            }
        )
        modules = [
            item
            for item in str(config.envs.get("TL_EXTENSION", "") or "").split(":")
            if item
        ]
        if extension["module"] not in modules:
            modules.append(extension["module"])
        config.envs["TL_EXTENSION"] = ":".join(modules)

    base_image_id = docker_image_id(base_image)
    result["base_image_id"] = base_image_id
    public_image = derive_tracelens_image_tag(
        config.framework, base_image_id, checkout.commit
    )
    if not extension and tl_config.runtime_patch_image_tag:
        public_image = tl_config.runtime_patch_image_tag
    derived_image = public_image
    if extension:
        derived_image = tl_config.runtime_patch_image_tag or (
            derive_tracelens_extension_image_tag(public_image, extension["sha256"])
        )
    result.update({"image": derived_image, "public_runtime_image": public_image})

    labels = _runtime_labels(config.framework, base_image_id, checkout.commit)
    derived_labels = dict(labels)
    if extension:
        derived_labels[EXTENSION_SHA256_LABEL] = extension["sha256"]
    force = tl_config.runtime_patch_force_rebuild
    if not force and _reusable_image(derived_image, derived_labels, result):
        result["reason"] = "derived image already exists"
        return result

    public_built = False
    if (
        force
        or public_image == derived_image
        or not _reusable_image(public_image, labels, result)
    ):
        result["command"] = _build_runtime_image(
            config.framework, base_image, base_image_id, public_image, checkout
        )
        public_built = True

    extension_built = False
    if extension:
        logger.info(
            "Installing TraceLens extension %s (%s) into %s",
            extension["filename"],
            extension["sha256"][:12],
            derived_image,
        )
        extension_cmd = _build_extension_overlay_image(
            base_image=public_image,
            derived_image=derived_image,
            extension=extension,
        )
        result["extension_command"] = extension_cmd[:-1] + [
            "<temporary-build-context>"
        ]
        extension_built = True

    result["public_runtime_built"] = public_built
    result["extension_built"] = extension_built
    result["built"] = public_built or extension_built
    result["skipped"] = not result["built"]
    if public_built and extension_built:
        result["reason"] = "derived image and extension built"
    elif extension_built:
        result["reason"] = "extension image built"
    else:
        result["reason"] = "derived image built"
    return result


__all__ = [
    "TRACELENS_RUNTIME_DOCKERFILE",
    "TraceLensCheckout",
    "derive_tracelens_extension_image_tag",
    "derive_tracelens_image_tag",
    "docker_image_exists",
    "docker_image_id",
    "inspect_tracelens_extension_wheel",
    "prepare_tracelens_runtime_image",
    "resolve_tracelens_checkout",
]
