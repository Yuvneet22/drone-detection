"""
Configuration management module for the Anti-Drone Detection System.
Handles loading, validation, and access to all configuration files.
"""
import os
from pathlib import Path
from typing import Any, Dict, Optional, Union
import yaml
from functools import lru_cache


class ConfigManager:
    """Centralized configuration manager using singleton pattern."""

    _instance: Optional['ConfigManager'] = None
    _configs: Dict[str, Dict[str, Any]] = {}
    _project_root: Optional[Path] = None

    def __new__(cls) -> 'ConfigManager':
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        if self._project_root is None:
            # Find project root by looking for main.yaml
            current = Path(__file__).resolve().parent.parent.parent
            while current != current.parent:
                if (current / "configs" / "main.yaml").exists():
                    self._project_root = current
                    break
                current = current.parent
            else:
                self._project_root = Path.cwd()

    @property
    def project_root(self) -> Path:
        return self._project_root

    def load_config(self, config_name: str, subdir: str = "") -> Dict[str, Any]:
        """Load a YAML configuration file."""
        cache_key = f"{subdir}/{config_name}" if subdir else config_name

        if cache_key in self._configs:
            return self._configs[cache_key]

        config_path = self._project_root / "configs" / subdir / config_name
        if not config_path.exists():
            # Try with .yaml extension
            if not config_name.endswith(('.yaml', '.yml')):
                config_path = config_path.with_suffix('.yaml')

        if not config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")

        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)

        self._configs[cache_key] = config
        return config

    def get(self, key: str, default: Any = None, config_name: str = "main.yaml", subdir: str = "") -> Any:
        """Get a configuration value using dot notation (e.g., 'api.port')."""
        config = self.load_config(config_name, subdir)
        keys = key.split('.')
        value = config

        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default

        return value

    def get_model_config(self, model_id: str) -> Dict[str, Any]:
        """Get configuration for a specific model from the registry."""
        main_config = self.load_config("main.yaml")
        for model in main_config.get('model_registry', {}).get('models', []):
            if model.get('id') == model_id:
                # Load the model-specific config
                model_config = self.load_config(model['config'])
                model_config['registry_info'] = model
                return model_config
        raise ValueError(f"Model not found in registry: {model_id}")

    def get_all_model_configs(self) -> Dict[str, Dict[str, Any]]:
        """Get all model configurations from the registry."""
        main_config = self.load_config("main.yaml")
        models = {}
        for model in main_config.get('model_registry', {}).get('models', []):
            model_id = model['id']
            model_config = self.load_config(model['config'])
            model_config['registry_info'] = model
            models[model_id] = model_config
        return models

    def get_path(self, path_key: str) -> Path:
        """Get an absolute path from the paths configuration."""
        main_config = self.load_config("main.yaml")
        relative_path = main_config.get('paths', {}).get(path_key, '')
        return self._project_root / relative_path

    def reload(self) -> None:
        """Clear cache and reload all configurations."""
        self._configs.clear()


# Global instance
config = ConfigManager()


@lru_cache(maxsize=1)
def get_config() -> ConfigManager:
    """Get the global configuration manager instance."""
    return config