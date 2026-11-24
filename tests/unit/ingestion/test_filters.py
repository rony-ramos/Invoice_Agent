"""Filtro `include_patterns`: glob seguro sobre rutas remotas (sin regex, sin ReDoS)."""

from __future__ import annotations

import time

import pytest
from fakes import catmus_name as _catmus

from invoice_agent.ingestion.errors import ConfigError
from invoice_agent.ingestion.filters import (
    MAX_PATTERN_CHARS,
    MAX_PATTERNS,
    IncludeFilter,
)

SPA_ONLY = ["README.md", ".gitattributes", "data/*/L<spa>.*.parquet"]


# --- semantica ------------------------------------------------------------------


def test_catmus_spanish_shards_match_and_other_languages_do_not() -> None:
    flt = IncludeFilter(SPA_ONLY)
    assert flt.matches(_catmus("spa"))
    assert flt.matches(_catmus("spa", "validation", 1))
    for lang in ("fra", "eng", "lat", "ita", "spa2"):
        assert not flt.matches(_catmus(lang)), lang
    assert flt.matches("README.md") and flt.matches(".gitattributes")


@pytest.mark.parametrize(
    "path",
    [
        "data/train/L<spa>.x.parquet.bak",  # sufijo extra
        "data/train/L<spa>.x.csv",  # otra extension
        "data/L<spa>.x.parquet",  # un nivel menos
        "data/train/extra/L<spa>.x.parquet",  # un nivel mas: `*` no cruza `/`
        "other/train/L<spa>.x.parquet",  # otro directorio
        "data/train/l<spa>.x.parquet",  # distingue mayusculas
        "docs/README.md",  # `README.md` es de la raiz
        "README.md.txt",
        "",
    ],
)
def test_spanish_pattern_set_is_not_over_permissive(path: str) -> None:
    assert not IncludeFilter(SPA_ONLY).matches(path)


def test_star_and_question_mark_stay_inside_one_segment() -> None:
    assert IncludeFilter(["a/*.txt"]).matches("a/b.txt")
    assert not IncludeFilter(["a/*.txt"]).matches("a/b/c.txt")
    assert IncludeFilter(["a/?.txt"]).matches("a/b.txt")
    assert not IncludeFilter(["a/?.txt"]).matches("a/bb.txt")
    assert IncludeFilter(["*"]).matches("solo") and not IncludeFilter(["*"]).matches("a/b")
    abc = IncludeFilter(["a*b*c"])
    assert abc.matches("aXXbYYc") and not abc.matches("acb")


def test_globstar_is_zero_or_more_whole_segments() -> None:
    flt = IncludeFilter(["data/**/x.bin"])
    assert flt.matches("data/x.bin")
    assert flt.matches("data/a/x.bin")
    assert flt.matches("data/a/b/c/x.bin")
    assert not flt.matches("data/a/y.bin")
    assert not flt.matches("other/a/x.bin")
    assert IncludeFilter(["**"]).matches("a/b/c")
    pngs = IncludeFilter(["**/*.png"])
    assert pngs.matches("x.png") and pngs.matches("a/b/x.png")
    assert not pngs.matches("a/b/x.jpg")


def test_special_characters_are_literals_and_any_pattern_may_match() -> None:
    assert IncludeFilter(["L<spa>"]).matches("L<spa>")
    assert not IncludeFilter(["L<spa>"]).matches("L_spa_")  # el patron se aplica al nombre REMOTO
    assert IncludeFilter(["a.b"]).matches("a.b") and not IncludeFilter(["a.b"]).matches("aXb")
    assert IncludeFilter(["x", "y"]).matches("y") and not IncludeFilter(["x", "y"]).matches("z")
    assert IncludeFilter(["ñandú*"]).matches("ñandú 01.jpg")


def test_filter_exposes_patterns_and_truthiness() -> None:
    flt = IncludeFilter(["a", "b/*"])
    assert flt.patterns == ("a", "b/*") and bool(flt)
    assert not bool(IncludeFilter([]))
    assert not IncludeFilter([]).matches("anything")  # vacio: no selecciona nada por si mismo


# --- validacion de patrones -----------------------------------------------------


@pytest.mark.parametrize(
    "pattern",
    [
        "",
        "   ",
        " a",
        "a ",
        "/abs/x",
        "a//b",
        "a/",
        "../x",
        "a/../b",
        "a/./b",
        ".",
        "a[b]",
        "a{b,c}",
        "a\\b",
        "a**b",
        "**a/x",
        "a/b**",
        "a\x00b",
        "a\tb",
        "x" * (MAX_PATTERN_CHARS + 1),
    ],
)
def test_invalid_patterns_are_rejected(pattern: str) -> None:
    with pytest.raises(ConfigError):
        IncludeFilter([pattern])


@pytest.mark.parametrize("bad", ["data/*.parquet", 42, None, {"a": 1}])
def test_the_container_must_be_a_list_of_strings(bad: object) -> None:
    with pytest.raises(ConfigError):
        IncludeFilter(bad)  # type: ignore[arg-type]


def test_non_string_items_are_rejected() -> None:
    with pytest.raises(ConfigError):
        IncludeFilter(["ok", 3])  # type: ignore[list-item]


def test_too_many_patterns_are_rejected_but_the_limit_itself_is_fine() -> None:
    IncludeFilter([f"f{i}" for i in range(MAX_PATTERNS)])
    with pytest.raises(ConfigError):
        IncludeFilter([f"f{i}" for i in range(MAX_PATTERNS + 1)])


# --- coste acotado (sin ReDoS) --------------------------------------------------


def test_pathological_patterns_finish_quickly() -> None:
    flt = IncludeFilter(["*a*a*a*a*a*a*a*a*b", "**/**/**/**/*a*a*a*b"])
    hostile = "a" * 200
    started = time.perf_counter()
    for _ in range(50):
        assert not flt.matches(hostile)
        assert not flt.matches("/".join([hostile] * 8))
    assert time.perf_counter() - started < 5.0  # holgado: el coste es polinomico
