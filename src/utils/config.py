"""
Fonte única de configuração do projeto: config/main_config.yaml.

O código não guarda cópias dos valores do YAML. Cada módulo pede a sua seção com `config_section(config, nome)`:
a base é sempre a seção do main_config.yaml e o dict `config` recebido (o próprio YAML carregado pelo chamador,
ou um dict parcial nos testes) sobrescreve só as chaves que trouxer. Se o YAML não tiver a seção ou a chave,
a execução para com ConfigError, em vez de cair num valor escondido no código.
"""

from copy import deepcopy
from functools import lru_cache
from pathlib import Path

import yaml

BASE_DIR = Path(__file__).resolve().parent.parent.parent
CONFIG_PATH = BASE_DIR / "config" / "main_config.yaml"


class ConfigError(KeyError):
    """Seção ou chave ausente no config/main_config.yaml."""

    def __str__(self):
        return str(self.args[0]) if self.args else ""


@lru_cache(maxsize=1)
def _project_yaml():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def project_config():
    """Cópia do main_config.yaml inteiro."""
    return deepcopy(_project_yaml())


def deep_merge(base, override):
    """`override` sobre `base`; dicts aninhados são mesclados, o resto é substituído."""
    out = deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = deepcopy(value)
    return out


def config_section(config, name):
    """Seção `name` do main_config.yaml, sobrescrita pelo que `config[name]` trouxer."""
    base = _project_yaml().get(name)
    if not isinstance(base, dict):
        raise ConfigError(f"config/main_config.yaml sem a seção `{name}`.")
    return deep_merge(base, (config or {}).get(name))


def config_value(config, key):
    """Valor de primeiro nível (ex.: random_seed): o de `config`, se houver; senão o do main_config.yaml."""
    if config and key in config:
        return config[key]
    if key not in _project_yaml():
        raise ConfigError(f"config/main_config.yaml sem a chave `{key}`.")
    return _project_yaml()[key]


def require(cfg, keys, section):
    """Garante que a seção tem todas as `keys` (ConfigError com a lista do que falta)."""
    missing = [k for k in keys if k not in cfg]
    if missing:
        raise ConfigError(f"config/main_config.yaml: seção `{section}` sem {missing}.")
    return cfg
