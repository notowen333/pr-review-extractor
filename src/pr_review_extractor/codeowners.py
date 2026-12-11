"""GitHub CODEOWNERS parser and path matcher."""

from __future__ import annotations

import fnmatch
import re
from pathlib import PurePosixPath

from pr_review_extractor.models import CodeownersRule


def parse_codeowners(content: str) -> list[CodeownersRule]:
    """Parse a GitHub CODEOWNERS file into ordered rules."""
    rules: list[CodeownersRule] = []
    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        # Strip inline comments preceded by whitespace
        line = re.split(r"\s+#", line, maxsplit=1)[0].strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        pattern = parts[0]
        owners = [p.lstrip("@").lower() for p in parts[1:] if p.startswith("@") or "@" in p]
        if owners:
            rules.append(CodeownersRule(pattern=pattern, owners=owners))
    return rules


def _pattern_matches_path(pattern: str, file_path: str) -> bool:
    """Approximate GitHub CODEOWNERS gitignore-style path matching."""
    norm_path = file_path.lstrip("/")
    if not norm_path:
        return False

    if pattern == "*":
        return True

    anchored = pattern.startswith("/")
    dir_only = pattern.endswith("/")
    cleaned = pattern.lstrip("/")

    if dir_only:
        prefix = cleaned.rstrip("/")
        if anchored:
            return norm_path == prefix or norm_path.startswith(prefix + "/")
        # Unanchored directory pattern matches any path segment
        parts = PurePosixPath(norm_path).parts
        if "/" not in prefix:
            return prefix in parts[:-1] or norm_path.startswith(prefix + "/")
        return norm_path.startswith(prefix + "/") or f"/{prefix}/" in f"/{norm_path}"

    if anchored:
        return _glob_match(norm_path, cleaned)

    if "/" in cleaned:
        return _glob_match(norm_path, cleaned)

    # Pattern without slash matches basename or full path
    basename = PurePosixPath(norm_path).name
    return fnmatch.fnmatch(basename, cleaned) or _glob_match(norm_path, cleaned)


def _glob_match(path: str, pattern: str) -> bool:
    """Match a POSIX path against a glob pattern supporting '**'."""
    if "**" not in pattern:
        return fnmatch.fnmatch(path, pattern)
    # Translate ** to regex safely
    regex_parts: list[str] = []
    i = 0
    while i < len(pattern):
        if pattern[i : i + 2] == "**":
            if i + 2 < len(pattern) and pattern[i + 2] == "/":
                regex_parts.append("(?:.*/)?")
                i += 3
            else:
                regex_parts.append(".*")
                i += 2
        elif pattern[i] == "*":
            regex_parts.append("[^/]*")
            i += 1
        elif pattern[i] == "?":
            regex_parts.append("[^/]")
            i += 1
        else:
            regex_parts.append(re.escape(pattern[i]))
            i += 1
    regex = "^" + "".join(regex_parts) + "$"
    return re.match(regex, path) is not None


def owners_for_path(rules: list[CodeownersRule], file_path: str | None) -> list[str]:
    """Return the effective CODEOWNERS list for file_path (last matching rule wins)."""
    if not file_path or not rules:
        return []
    matched: list[str] = []
    for rule in rules:
        if _pattern_matches_path(rule.pattern, file_path):
            matched = rule.owners
    return matched


def all_individual_codeowners(rules: list[CodeownersRule]) -> dict[str, list[str]]:
    """Map individual GitHub logins (excluding @org/team entries) to their owned patterns."""
    mapping: dict[str, list[str]] = {}
    for rule in rules:
        for owner in rule.owners:
            # Skip org/team entries and emails when mapping individual usernames
            if "/" in owner or "@" in owner:
                continue
            mapping.setdefault(owner, []).append(rule.pattern)
    return mapping
