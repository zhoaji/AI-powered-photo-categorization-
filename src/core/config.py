"""Configuration management with hot-reload and prompt hash tracking."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class AppConfig:
    project_root: Path
    models_cfg_path: Path
    taxonomy_cfg_path: Path
    models: dict[str, Any]
    taxonomy: dict[str, Any]

    @property
    def runtime(self) -> dict[str, Any]:
        return self.models["runtime"]

    @property
    def active_models(self) -> dict[str, str]:
        return self.models["active_models"]

    @property
    def schema_version(self) -> str:
        return str(self.taxonomy.get("schema_version", "1.0.0"))

    def resolve_path(self, rel_or_abs: str | Path) -> Path:
        p = Path(rel_or_abs)
        return p if p.is_absolute() else (self.project_root / p)

    def ensure_dirs(self) -> None:
        rt = self.runtime
        for key in ("data_dir", "models_dir", "work_cache_dir", "thumbs_dir", "lancedb_dir"):
            self.resolve_path(rt[key]).mkdir(parents=True, exist_ok=True)
        self.resolve_path(rt["db_path"]).parent.mkdir(parents=True, exist_ok=True)

    def get_provider_cfg(self, role: str) -> tuple[str, dict[str, Any]]:
        model_id = self.active_models[role]
        if model_id not in self.models["providers"]:
            raise KeyError(f"Active model '{model_id}' for role '{role}' not found in models.yaml")
        return model_id, self.models["providers"][model_id]

    def get_provider_cfg_by_id(self, model_id: str) -> dict[str, Any]:
        if model_id not in self.models["providers"]:
            raise KeyError(f"Model ID '{model_id}' not found in models.yaml")
        return self.models["providers"][model_id]

    def prompt_bank_digest(self) -> str:
        """Compute deterministic hash of all taxonomy prompts so prompt cache auto-updates."""
        payload = {
            "face_gates": self.taxonomy.get("face_gates", {}),
            "categories": self.taxonomy.get("categories", {}),
        }
        canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()[:16]

    def collect_all_prompts(self) -> list[str]:
        """Collect unique prompt texts across Gate 2, body fallback, and all 9 categories."""
        prompts: list[str] = []
        seen: set[str] = set()

        def _add_many(items: list[str]) -> None:
            for item in items:
                text = item.strip()
                if text and text not in seen:
                    seen.add(text)
                    prompts.append(text)

        fg = self.taxonomy.get("face_gates", {})
        groups = fg.get("gate2_contrastive", {}).get("groups", {})
        for grp_prompts in groups.values():
            _add_many(grp_prompts)

        bf = fg.get("body_fallback", {})
        _add_many(bf.get("positive_prompts", []))
        _add_many(bf.get("negative_prompts", []))

        for cat_cfg in self.taxonomy.get("categories", {}).values():
            if isinstance(cat_cfg, dict):
                _add_many(cat_cfg.get("positive_prompts", []))
                _add_many(cat_cfg.get("negative_prompts", []))

        return prompts

    def reload_taxonomy(self) -> None:
        self.taxonomy = yaml.safe_load(self.taxonomy_cfg_path.read_text(encoding="utf-8"))

    def reload(self) -> None:
        self.models = yaml.safe_load(self.models_cfg_path.read_text(encoding="utf-8"))
        self.reload_taxonomy()
        self.ensure_dirs()


def load_config(
    project_root: Path | None = None,
    models_yaml: Path | None = None,
    taxonomy_yaml: Path | None = None,
) -> AppConfig:
    root = project_root or PROJECT_ROOT
    m_path = models_yaml or (root / "configs" / "models.yaml")
    t_path = taxonomy_yaml or (root / "configs" / "taxonomy.yaml")
    models_data = yaml.safe_load(m_path.read_text(encoding="utf-8"))
    taxonomy_data = yaml.safe_load(t_path.read_text(encoding="utf-8"))
    cfg = AppConfig(
        project_root=root,
        models_cfg_path=m_path,
        taxonomy_cfg_path=t_path,
        models=models_data,
        taxonomy=taxonomy_data,
    )
    cfg.ensure_dirs()
    return cfg
