"""Per-user filesystem path sandbox preventing cross-user folder browsing, symlink escape, and unauthorized disk deletion."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any


def resolve_safe_path(raw_path: str | Path) -> str:
    """Resolve symlinks on local paths while preserving fast abspath on /gvfs FUSE mounts."""
    raw = str(raw_path).strip()
    if not raw:
        return ""
    if "/gvfs" in raw:
        return os.path.abspath(raw).rstrip("/") or "/"
    return os.path.realpath(raw).rstrip("/") or "/"


def is_subpath_or_equal(target_real: str, prefix_real: str) -> bool:
    if not target_real or not prefix_real:
        return False
    t = target_real.rstrip("/") or "/"
    p = prefix_real.rstrip("/") or "/"
    if p == "/":
        return True
    return t == p or t.startswith(f"{p}/")


class PathSandbox:
    """Enforces strict per-user filesystem visibility and disk-write/delete boundaries."""

    def __init__(self, *, users_root_dir: Path, auth_dir: Path, project_root: Path) -> None:
        self.users_root_real = resolve_safe_path(users_root_dir)
        self.auth_dir_real = resolve_safe_path(auth_dir)
        self.project_root = project_root

    def _is_protected_internal_vault_path(self, target_real: str, own_library_real: str) -> bool:
        """
        Never allow any user (even via folder browser) to mount `data/auth/` or internal SQLite/cache
        vault folders (`data/users/<other_uid>/...`), except the user's own `library` directory!
        """
        if is_subpath_or_equal(target_real, self.auth_dir_real):
            return True
        if is_subpath_or_equal(target_real, self.users_root_real):
            # Inside data/users/: ONLY allow the user's own `library` directory (and subfolders inside it)
            if is_subpath_or_equal(target_real, own_library_real):
                return False
            return True
        return False

    def has_wildcard_access(self, user: dict[str, Any]) -> bool:
        roots = user.get("allowed_roots") or []
        return user.get("role") == "admin" and ("*" in roots)

    def get_effective_roots(self, user: dict[str, Any], user_library_dir: Path) -> list[str]:
        own_lib = resolve_safe_path(user_library_dir)
        roots: list[str] = [own_lib]
        for r in user.get("allowed_roots") or []:
            rs = str(r).strip()
            if not rs or rs == "*":
                continue
            resolved = resolve_safe_path(rs)
            if resolved and resolved not in roots and not self._is_protected_internal_vault_path(resolved, own_lib):
                roots.append(resolved)
        return roots

    def check_path_access(
        self,
        user: dict[str, Any],
        target_path: str | Path,
        user_library_dir: Path,
    ) -> tuple[bool, str, str]:
        """
        Verify whether `user` is permitted to browse or mount `target_path`.
        Returns (allowed, resolved_path, denial_reason).
        """
        own_lib = resolve_safe_path(user_library_dir)
        resolved = resolve_safe_path(target_path)
        if not resolved:
            return False, "", "目录路径不能为空"

        if self._is_protected_internal_vault_path(resolved, own_lib):
            return False, resolved, "无权访问系统认证库或其他用户的私有数据目录"

        if self.has_wildcard_access(user):
            return True, resolved, ""

        allowed_roots = self.get_effective_roots(user, user_library_dir)
        if any(is_subpath_or_equal(resolved, root) for root in allowed_roots):
            return True, resolved, ""

        return False, resolved, "您没有该目录的访问权限，请选择个人私有空间或联系管理员授权对应目录"

    def clamp_parent_for_browser(
        self,
        user: dict[str, Any],
        current_real: str,
        user_library_dir: Path,
    ) -> str | None:
        """Return parent directory path ONLY if `user` also has permission to browse that parent."""
        cur_p = Path(current_real)
        if cur_p.parent == cur_p:
            return None
        parent_str = str(cur_p.parent)
        ok, resolved_parent, _ = self.check_path_access(user, parent_str, user_library_dir)
        return resolved_parent if ok else None

    def build_shortcuts(
        self,
        user: dict[str, Any],
        user_library_dir: Path,
    ) -> list[dict[str, str]]:
        """Build directory picker shortcuts tailored strictly to the user's permission scope."""
        user_library_dir.mkdir(parents=True, exist_ok=True)
        own_lib = resolve_safe_path(user_library_dir)
        shortcuts: list[dict[str, str]] = [
            {"label": "个人私有空间", "path": own_lib},
        ]
        seen = {own_lib}

        for r in user.get("allowed_roots") or []:
            rs = str(r).strip()
            if not rs or rs == "*":
                continue
            resolved = resolve_safe_path(rs)
            if resolved and resolved not in seen and Path(resolved).exists():
                seen.add(resolved)
                label_name = Path(resolved).name or resolved
                shortcuts.append({"label": f"授权目录 ({label_name})", "path": resolved})

        if self.has_wildcard_access(user):
            home = os.environ.get("HOME", "/home/nvidia")
            admin_cands = [
                {"label": "主目录", "path": home},
                {"label": "桌面", "path": f"{home}/Desktop"},
                {"label": "图片 (Pictures)", "path": f"{home}/Pictures"},
                {"label": "内置测试集 (test)", "path": str(self.project_root / "test")},
                {"label": "难例基准集", "path": str(self.project_root / "tests" / "fixtures" / "hard_cases")},
                {"label": "NAS 挂载 (/mnt)", "path": "/mnt"},
                {"label": "外接存储 (/media)", "path": "/media"},
                {"label": "局域网 SMB (/run/user/1000/gvfs)", "path": "/run/user/1000/gvfs"},
            ]
            for item in admin_cands:
                rp = resolve_safe_path(item["path"])
                if rp not in seen and Path(rp).exists():
                    seen.add(rp)
                    shortcuts.append({"label": item["label"], "path": rp})

        return shortcuts

    def can_delete_disk_file(
        self,
        user: dict[str, Any],
        file_path: str | Path,
        user_library_dir: Path,
    ) -> bool:
        """
        Users can ALWAYS physically delete files inside their own private `library/` folder.
        For external mounted NAS directories, physical deletion requires `can_delete_disk == True` AND path access.
        """
        own_lib = resolve_safe_path(user_library_dir)
        resolved = resolve_safe_path(file_path)
        if not resolved:
            return False
        if is_subpath_or_equal(resolved, own_lib):
            return True
        if not bool(user.get("can_delete_disk", False)):
            return False
        ok, _, _ = self.check_path_access(user, resolved, user_library_dir)
        return ok
