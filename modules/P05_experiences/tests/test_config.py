"""Tests of P05.8 (modules/P05_experiences/katas/config.py): a validated configuration."""

import dataclasses

import pytest


def raised(exc_type, call):
    """Run call; return the exception of type exc_type it raised, or None."""
    try:
        call()
    except exc_type as exc:
        return exc
    return None


def test_defaults(kata):
    cfg = kata("config").load_config()
    got = (cfg.seed, cfg.data.test_size, cfg.data.stratify, cfg.model.n_estimators)
    if got != (0, 0.25, True, 100) or cfg.model.max_depth is not None:
        pytest.fail(
            "configuration par défaut : attendu seed 0, test_size 0.25, stratify True, "
            f"100 arbres, max_depth None ; obtenu {cfg}",
            pytrace=False,
        )


def test_file_then_overrides(kata, tmp_path):
    path = tmp_path / "train.yaml"
    path.write_text("seed: 3\nmodel:\n  n_estimators: 200\n  max_depth: 12\n")
    cfg = kata("config").load_config(path, ["model.max_depth=null", "data.test_size=0.2"])
    got = {
        "seed": cfg.seed,
        "n_estimators": cfg.model.n_estimators,
        "max_depth": cfg.model.max_depth,
        "test_size": cfg.data.test_size,
        "min_samples_leaf": cfg.model.min_samples_leaf,
    }
    expected = {
        "seed": 3,
        "n_estimators": 200,
        "max_depth": None,
        "test_size": 0.2,
        "min_samples_leaf": 1,
    }
    if got != expected:
        pytest.fail(f"fichier puis surcharges : attendu {expected}, obtenu {got}", pytrace=False)


def test_overrides_are_read_as_yaml_values(kata):
    cfg = kata("config").load_config(overrides=["model.max_depth=8", "data.stratify=false"])
    if cfg.model.max_depth != 8 or type(cfg.model.max_depth) is not int:
        pytest.fail(
            f"surcharge model.max_depth=8 : attendu l'entier 8, obtenu {cfg.model.max_depth!r}",
            pytrace=False,
        )
    if cfg.data.stratify is not False:
        pytest.fail(
            f"surcharge data.stratify=false : attendu False, obtenu {cfg.data.stratify!r}",
            pytrace=False,
        )


@pytest.mark.parametrize(
    "where", ["override", "file"], ids=["unknown-key-in-override", "unknown-key-in-file"]
)
def test_unknown_key(kata, tmp_path, where):
    m = kata("config")
    if where == "override":
        call = lambda: m.load_config(overrides=["model.n_estimator=10"])  # noqa: E731
    else:
        path = tmp_path / "train.yaml"
        path.write_text("model:\n  n_estimator: 10\n")
        call = lambda: m.load_config(path)  # noqa: E731
    exc = raised(KeyError, call)
    if exc is None:
        pytest.fail(
            f"clé inconnue model.n_estimator ({where}) : attendu une KeyError, obtenu aucune",
            pytrace=False,
        )
    if "model.n_estimator" not in str(exc):
        pytest.fail(
            f"message de la KeyError : attendu le nom pointé model.n_estimator, obtenu {exc}",
            pytrace=False,
        )


def test_override_without_equal_sign(kata, expect_error):
    expect_error(
        ValueError,
        lambda: kata("config").load_config(overrides=["model.max_depth"]),
        "surcharge 'model.max_depth' (sans =)",
    )


BAD_VALUES = {
    "n_estimators-zero": ("model.n_estimators=0", ValueError, "model.n_estimators"),
    "max_depth-zero": ("model.max_depth=0", ValueError, "model.max_depth"),
    "min_samples_leaf-negative": (
        "model.min_samples_leaf=-2",
        ValueError,
        "model.min_samples_leaf",
    ),
    "test_size-one": ("data.test_size=1", ValueError, "data.test_size"),
    "seed-negative": ("seed=-1", ValueError, "seed"),
    "n_estimators-float": ("model.n_estimators=12.5", TypeError, "model.n_estimators"),
    "n_estimators-text": ("model.n_estimators=many", TypeError, "model.n_estimators"),
    "max_depth-bool": ("model.max_depth=true", TypeError, "model.max_depth"),
    "test_size-text": ("data.test_size=quarter", TypeError, "data.test_size"),
    "stratify-int": ("data.stratify=1", TypeError, "data.stratify"),
    "seed-bool": ("seed=true", TypeError, "seed"),
}


@pytest.mark.parametrize("key", list(BAD_VALUES))
def test_invalid_values(kata, key):
    override, error, field_name = BAD_VALUES[key]
    exc = raised(error, lambda: kata("config").load_config(overrides=[override]))
    if exc is None:
        pytest.fail(
            f"surcharge {override} : attendu une {error.__name__}, obtenu aucune", pytrace=False
        )
    if field_name not in str(exc):
        pytest.fail(
            f"message de l'erreur pour {override} : attendu le nom du champ {field_name}, "
            f"obtenu « {exc} »",
            pytrace=False,
        )


def test_direct_construction_is_validated(kata, expect_error):
    m = kata("config")
    expect_error(ValueError, lambda: m.ModelConfig(n_estimators=0), "ModelConfig(n_estimators=0)")
    expect_error(TypeError, lambda: m.ModelConfig(max_depth=2.5), "ModelConfig(max_depth=2.5)")
    expect_error(TypeError, lambda: m.DataConfig(test_size=True), "DataConfig(test_size=True)")
    expect_error(ValueError, lambda: m.TrainConfig(seed=-3), "TrainConfig(seed=-3)")


def test_config_is_frozen(kata, expect_error):
    cfg = kata("config").load_config()

    def change():
        cfg.model.n_estimators = 5

    expect_error(dataclasses.FrozenInstanceError, change, "modifier cfg.model.n_estimators")
