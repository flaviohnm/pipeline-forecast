"""main_config.yaml como fonte única: o código não guarda cópias dos valores e para com erro se faltar algo."""

import pytest

from src.utils import config as cfgmod
from src.utils.config import ConfigError, config_section, config_value, deep_merge, project_config, require


def test_section_vem_do_yaml_e_aceita_sobrescrita_parcial():
    yaml_hpo = project_config()["hpo"]
    assert config_section(None, "hpo") == yaml_hpo
    merged = config_section({"hpo": {"n_trials": 3, "sampler": {"group": False}}}, "hpo")
    assert merged["n_trials"] == 3 and merged["sampler"]["group"] is False
    assert merged["sampler"]["multivariate"] == yaml_hpo["sampler"]["multivariate"]  # preservado do YAML
    assert merged["reeval"] == yaml_hpo["reeval"]


def test_secao_ou_chave_ausente_no_yaml_gera_erro_claro():
    with pytest.raises(ConfigError, match="inexistente"):
        config_section({}, "inexistente")
    with pytest.raises(ConfigError, match="chave_inexistente"):
        config_value({}, "chave_inexistente")
    with pytest.raises(ConfigError, match=r"\['b'\]"):
        require({"a": 1}, ("a", "b"), "teste")


def test_config_value_prioriza_o_dict_recebido():
    assert config_value({}, "random_seed") == project_config()["random_seed"]
    assert config_value({"random_seed": 7}, "random_seed") == 7


def test_deep_merge_nao_altera_a_base():
    base = {"a": {"x": 1, "y": 2}}
    out = deep_merge(base, {"a": {"x": 9}})
    assert out == {"a": {"x": 9, "y": 2}} and base == {"a": {"x": 1, "y": 2}}


def test_yaml_sem_chave_obrigatoria_para_a_execucao(monkeypatch):
    from src.models.deep_profile import load_hpo_config
    from src.models.hybrid_hstep_backtest import load_hstep_config

    broken = project_config()
    del broken["hpo"]["space_version"]
    del broken["hybrid_hstep"]["fit_frac"]
    monkeypatch.setattr(cfgmod, "_project_yaml", lambda: broken)
    with pytest.raises(ConfigError, match="space_version"):
        load_hpo_config({})
    with pytest.raises(ConfigError, match="fit_frac"):
        load_hstep_config({})


def test_codigo_nao_tem_mais_padroes_duplicados():
    import src.models.deep_profile as dp
    import src.models.hybrid_hstep_backtest as hs
    import src.models.hybrid_variants as hv

    for mod, name in ((dp, "DEFAULT_DEEP_CONFIG"), (dp, "DEFAULT_HPO_CONFIG"), (hv, "DEFAULT_HYBRID_CONFIG"),
                      (hs, "DEFAULT_HSTEP_CONFIG")):
        assert not hasattr(mod, name), f"{mod.__name__}.{name} voltou a duplicar o main_config.yaml"
