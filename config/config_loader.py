"""Configuration loader for the malware classification project."""
import os
from pathlib import Path
from typing import Optional, Dict, Any
import yaml


class Config:
    """Configuration manager that loads settings from YAML and environment variables."""
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize configuration.
        
        Args:
            config_path: Path to config.yaml file. If None, looks for config.yaml
                        in project root or uses environment variables.
        """
        self.project_root = Path(__file__).parent.parent
        
        if config_path is None:
            config_path = self.project_root / "config" / "config.yaml"
        
        self.config_path = Path(config_path)
        self._config: Dict[str, Any] = {}
        self._load_config()
    
    def _load_config(self):
        """Load configuration from YAML file and environment variables."""
        if self.config_path.exists():
            with open(self.config_path, 'r') as f:
                self._config = yaml.safe_load(f) or {}
        else:
            self._config = {}
        
        self._override_from_env()
    
    def _override_from_env(self):
        """Override config values with environment variables."""
        env_prefix = "MALWARE_CLASSIFIER_"
        
        env_mappings = {
            "DATA_DIR": "paths.data_dir",
            "SAMPLES_DIR": "paths.samples_dir",
            "OUTPUT_DIR": "paths.output_dir",
            "FLEXO_CLIENT": "flexo.client_path",
            "USE_GPU": "training.use_gpu",
        }
        
        for env_key, config_key in env_mappings.items():
            env_value = os.environ.get(env_prefix + env_key)
            if env_value:
                keys = config_key.split(".")
                current = self._config
                for key in keys[:-1]:
                    current = current.setdefault(key, {})
                current[keys[-1]] = env_value
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value using dot notation.
        
        Args:
            key: Configuration key (e.g., "paths.data_dir")
            default: Default value if key not found
            
        Returns:
            Configuration value or default
        """
        keys = key.split(".")
        value = self._config
        for k in keys:
            if isinstance(value, dict):
                value = value.get(k)
            else:
                return default
            if value is None:
                return default
        return value
    
    def get_path(self, key: str, default: Optional[str] = None) -> Path:
        """
        Get a path configuration value and resolve it relative to project root if relative.
        
        Args:
            key: Configuration key (e.g., "paths.data_dir")
            default: Default path string if key not found
            
        Returns:
            Path object (absolute)
        """
        path_str = self.get(key, default)
        if path_str is None:
            raise ValueError(f"Path configuration '{key}' not found and no default provided")
        
        path = Path(path_str)
        
        if path.is_absolute():
            return path.resolve()
        
        path_str_norm = str(path).replace('\\', '/')
        if path_str_norm.startswith('data_dir/'):
            relative_part = path_str_norm.replace('data_dir/', '', 1)
            data_dir = self.get("paths.data_dir")
            if data_dir:
                data_dir_path = Path(data_dir)
                if not data_dir_path.is_absolute():
                    data_dir_path = self.project_root / data_dir_path
                return (data_dir_path / relative_part).resolve()
            else:
                return (self.project_root / "data" / relative_part).resolve()
        
        return (self.project_root / path).resolve()
    
    def __getitem__(self, key: str) -> Any:
        """Allow dictionary-like access."""
        return self.get(key)
    
    def __contains__(self, key: str) -> bool:
        """Check if key exists in config."""
        keys = key.split(".")
        value = self._config
        for k in keys:
            if not isinstance(value, dict) or k not in value:
                return False
            value = value[k]
        return True


_config_instance: Optional[Config] = None


def get_config(config_path: Optional[str] = None) -> Config:
    """
    Get the global configuration instance.
    
    Args:
        config_path: Optional path to config file. Only used on first call.
        
    Returns:
        Config instance
    """
    global _config_instance
    if _config_instance is None:
        _config_instance = Config(config_path)
    return _config_instance

