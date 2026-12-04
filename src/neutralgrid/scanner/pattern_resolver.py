"""Resolve the active pattern-profile artifact without the profile model.

The profile model and its promotion bundle are not part of this distribution.
The pattern profile
is still used by the optional profile gate, so this module keeps a fail-closed
resolver that understands only the pattern artifact pointer.
"""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Optional

from neutralgrid.core.config import get_config

logger = logging.getLogger(__name__)


def _hash_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def _safe_basename(value: object) -> bool:
    return (
        isinstance(value, str)
        and bool(value)
        and Path(value).name == value
        and not Path(value).is_absolute()
    )


def resolve_active_pattern_profile(
    profile_dir: Optional[Path] = None,
) -> tuple[Path, bool]:
    """Resolve the active pattern profile and its promotion provenance.

    Returns ``(path, promoted)``.  ``promoted`` is True only when the artifact
    was selected through a valid ``current.json`` pointer; the bootstrap
    fallback is an unpromoted cold-start artifact and must not carry admission
    or rejection authority.

    Resolution order:
      1. ``current.json`` with a valid ``active_pattern_profile`` (and optional
         matching ``pattern_profile_sha256``) returns that artifact as promoted.
      2. Absent ``current.json`` falls back to ``pattern_profile.json`` as an
         unpromoted bootstrap candidate.
      3. A corrupt pointer or missing artifact returns a non-existent sentinel so
         the caller's ``exists()`` check fails closed.
    """
    if profile_dir is None:
        profile_dir = Path(get_config().base_dir) / "data" / "profile"
    current = profile_dir / "current.json"
    bootstrap = profile_dir / "pattern_profile.json"
    if current.exists():
        try:
            pointer = json.loads(current.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning(
                "Failed to parse pattern current.json at %s: %s", current, exc
            )
            return profile_dir / "_corrupt_pattern_current_json.missing", False
        if not isinstance(pointer, dict) or not _safe_basename(
            pointer.get("active_pattern_profile")
        ):
            logger.warning(
                "Pattern current.json missing a valid active_pattern_profile: %r",
                pointer,
            )
            return profile_dir / "_corrupt_pattern_current_json.missing", False
        candidate = profile_dir / str(pointer["active_pattern_profile"])
        if not candidate.exists():
            logger.warning(
                "Pattern current.json points to missing artifact: %s", candidate
            )
            return profile_dir / "_missing_pattern_profile.missing", False
        expected = pointer.get("pattern_profile_sha256")
        if (
            isinstance(expected, str)
            and expected
            and _hash_file(candidate) != expected
        ):
            logger.warning("Pattern profile hash mismatch for %s", candidate)
            return profile_dir / "_pattern_profile_hash_mismatch.missing", False
        # A valid pointer does not promote an artifact that declares itself an
        # unpromoted cold-start bootstrap; the artifact's own manifest wins.
        if candidate.resolve() == bootstrap.resolve():
            manifest = profile_dir / "pattern_profile_bootstrap_manifest.json"
            if manifest.exists():
                try:
                    payload = json.loads(manifest.read_text(encoding="utf-8"))
                except Exception as exc:
                    logger.warning(
                        "Cannot read bootstrap manifest %s: %s", manifest, exc
                    )
                    payload = {}
                if (
                    isinstance(payload, dict)
                    and isinstance(payload.get("safety"), dict)
                    and payload["safety"].get("unpromoted") is True
                ):
                    logger.warning(
                        "Pattern current.json points at the unpromoted bootstrap "
                        "%s — score authority withheld",
                        candidate,
                    )
                    return candidate, False
        return candidate, True
    if bootstrap.exists():
        logger.warning(
            "Pattern current.json absent at %s — using unpromoted bootstrap %s",
            current,
            bootstrap,
        )
        return bootstrap, False
    return profile_dir / "_no_pattern_current_json.missing", False


def resolve_active_pattern_profile_path(profile_dir: Optional[Path] = None) -> Path:
    """Resolve the active pattern profile path (promotion provenance discarded)."""
    return resolve_active_pattern_profile(profile_dir)[0]

