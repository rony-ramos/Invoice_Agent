"""Pruebas offline del evaluador DS-03 (sin red, sin modelos reales)."""

from __future__ import annotations

import hashlib
import io
import json
import pathlib
from collections.abc import Mapping, Sequence
from typing import Any

import pytest
from PIL import Image

from invoice_agent.agent.engines import Recognition, TextRegion
from invoice_agent.agent.llm import LLMResponse, ToolCall
from invoice_agent.evaluation import ds03
from invoice_agent.evaluation.ds03 import (
    CachedEngine,
    Engines,
    EvaluationError,
    LocalSource,
    UsageMeter,
    bootstrap_mean,
    build_split,
    mcnemar_exact,
    read_document,
    select_dev,
    select_entries,
    split_digest,
)

REPO_SPLIT = pathlib.Path(__file__).resolve().parents[3] / "evaluation" / "splits" / "ds03_v1.json"
# Cambia solo si se regenera la particion a proposito (rompe la comparabilidad de resultados).
REPO_SPLIT_SHA256 = "83f24c4502a5b91924dd5dba30d90159cccedf58e46383ef4c94c3c14a0df187"


# --- Particion -----------------------------------------------------------------------------


def _meta(doc_id: str, category: str, *, render: str = "image", **extra: Any) -> dict[str, Any]:
    return {
        "doc_id": doc_id,
        "category": category,
        "render": render,
        "kind": "invoice",
        "pages": 1,
        "file_name": f"documents/{doc_id}.png",
        "sha256": hashlib.sha256(doc_id.encode()).hexdigest(),
        "expected": {},
        **extra,
    }


def _synthetic_metadata() -> list[dict[str, Any]]:
    rows = [_meta(f"handwritten-{i}", "handwritten") for i in range(3)]
    rows += [_meta(f"photo-{i}", "photo") for i in range(15)]
    rows += [_meta(f"clean-{i}", "clean", render="pdf") for i in range(15)]
    rows.append(_meta("multi-1", "clean", render="pdf", kind="multi_invoice"))
    rows.append(_meta("two-pages", "clean", render="pdf", pages=2))
    return rows


def test_split_is_deterministic_and_disjoint() -> None:
    meta = _synthetic_metadata()
    split = build_split(meta)
    assert split == build_split(list(reversed(meta)))
    dev = {r["doc_id"] for r in split["dev"]}
    test = {r["doc_id"] for r in split["test"]}
    assert len(dev) == 20 and not dev & test
    assert len(dev) + len(test) == 33  # sin multi_invoice ni documentos de 2 paginas
    assert {f"handwritten-{i}" for i in range(3)} <= dev
    assert split_digest(split) == split_digest(json.loads(json.dumps(split)))


def test_select_dev_follows_notebook_quota() -> None:
    cands = ds03.eligible_invoices(_synthetic_metadata())
    picked = select_dev(cands)
    by_cat = {c: sum(1 for d in picked if d.startswith(c)) for c in ("handwritten", "photo")}
    # 3 manuscritas, luego (20 - 3) // 2 = 8 imagenes y el resto PDF.
    assert by_cat == {"handwritten": 3, "photo": 8}
    assert picked == sorted(picked)


def test_committed_split_is_unchanged() -> None:
    split = ds03.load_split(REPO_SPLIT)
    assert split_digest(split) == REPO_SPLIT_SHA256 == ds03.SPLIT_SHA256
    assert split["counts"] == {"dev": 20, "test": 137}
    dev_cats = [r["category"] for r in split["dev"]]
    assert dev_cats.count("handwritten") == 8
    assert "handwritten" not in {r["category"] for r in split["test"]}
    assert not {r["doc_id"] for r in split["dev"]} & {r["doc_id"] for r in split["test"]}


def test_select_entries_checks_hashes_and_limit() -> None:
    meta = _synthetic_metadata()
    split = build_split(meta)
    entries = select_entries(split, "all", meta, limit=5)
    assert len(entries) == 5 and entries == sorted(entries, key=lambda e: e["doc_id"])
    assert {e["split"] for e in select_entries(split, "dev", meta)} == {"dev"}
    tampered = [dict(m, sha256="0" * 64) if m["doc_id"] == "photo-1" else m for m in meta]
    with pytest.raises(EvaluationError):
        ds03.check_split_against_metadata(split, tampered)
    with pytest.raises(EvaluationError):
        select_entries(split, "all", tampered)


# --- Fuentes --------------------------------------------------------------------------------


def test_local_source_rejects_traversal_and_bad_hash(tmp_path: pathlib.Path) -> None:
    (tmp_path / "corpus" / "v1" / "documents").mkdir(parents=True)
    (tmp_path / "corpus" / "v1" / "documents" / "a.png").write_bytes(b"abc")
    source = LocalSource(tmp_path)
    with pytest.raises(EvaluationError):
        source.read("../secret.txt")
    entry = {"doc_id": "a", "file_name": "documents/a.png", "sha256": "0" * 64}
    with pytest.raises(EvaluationError):
        read_document(source, entry)
    good = dict(entry, sha256=hashlib.sha256(b"abc").hexdigest())
    assert read_document(source, good) == b"abc"


def test_blob_source_uses_ingestion_layout() -> None:
    class FakeBlob:
        def __init__(self, name: str) -> None:
            self.name = name

        def download_blob(self) -> Any:
            return self

        def readall(self) -> bytes:
            return self.name.encode()

    class FakeService:
        def get_blob_client(self, *, container: str, blob: str) -> FakeBlob:
            assert container == "raw"
            return FakeBlob(blob)

    source = ds03.BlobSource(account_name="acct", service_client=FakeService())
    raw = source.read("corpus/v1/metadata.jsonl")
    assert raw.decode() == f"DS-03/{ds03.DS03_REVISION}/original/corpus/v1/metadata.jsonl"
    with pytest.raises(EvaluationError):
        ds03.BlobSource.from_env({})


# --- Motores y estadistica -----------------------------------------------------------------


class FakeOCR:
    def __init__(self, regions: list[TextRegion]) -> None:
        self.regions = regions
        self.calls = 0

    def detect_and_recognize(self, image: Any) -> list[TextRegion]:
        self.calls += 1
        return list(self.regions)

    def recognize(self, image: Any) -> Recognition:
        self.calls += 1
        return Recognition("x", 0.9, "fake", 1.0)


def test_cached_engine_reuses_results_per_image() -> None:
    inner = FakeOCR([TextRegion("r0", (0, 0, 10, 10), "Total 1.00", 0.9, "fake")])
    cached = CachedEngine(inner)
    white, black = Image.new("RGB", (8, 8), "white"), Image.new("RGB", (8, 8), "black")
    first = cached.detect_and_recognize(white)
    first.append("mutated")
    assert len(cached.detect_and_recognize(white)) == 1
    cached.detect_and_recognize(black)
    cached.recognize(white)
    cached.recognize(white)
    assert inner.calls == 3 and (cached.hits, cached.misses) == (2, 3)


def test_usage_meter_counts_calls_and_tokens() -> None:
    class Inner:
        def __init__(self, usage: Any) -> None:
            self.usage = usage

        def chat(self, messages: Any, tools: Any = None) -> LLMResponse:
            return LLMResponse(content="{}", usage=self.usage)

    meter = UsageMeter(Inner({"prompt_tokens": 100, "completion_tokens": 7}))
    meter.chat([])
    meter.chat([])
    assert meter.snapshot() == {"llm_calls": 2, "prompt_tokens": 200, "completion_tokens": 14}
    meter.reset()
    assert meter.snapshot()["llm_calls"] == 0
    silent = UsageMeter(Inner(None))
    silent.chat([])
    assert silent.snapshot() == {"llm_calls": 1, "prompt_tokens": None, "completion_tokens": None}


def test_mcnemar_exact_and_bootstrap() -> None:
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(0, 5) == pytest.approx(0.0625)
    assert mcnemar_exact(3, 3) == 1.0
    stat = bootstrap_mean([1.0, 0.0, 1.0, 1.0], n_bootstrap=500, seed=1)
    assert stat["mean"] == 0.75
    assert stat["ci95"][0] <= 0.75 <= stat["ci95"][1]
    assert stat == bootstrap_mean([1.0, 0.0, 1.0, 1.0], n_bootstrap=500, seed=1)
    assert bootstrap_mean([])["mean"] is None


# --- Extremo a extremo con espejo local ------------------------------------------------------

EXPECTED = {
    "invoice_number": "9518",
    "invoice_date": "2026-11-20",
    "total": 87.2,
    "currency": "USD",
    "scored": ["invoice_number", "invoice_date", "total", "currency"],
}
REGIONS = [
    TextRegion("r0", (10, 10, 200, 40), "Invoice No: 9518", 0.97, "fake"),
    TextRegion("r1", (10, 60, 200, 90), "Date: 2026-11-20", 0.96, "fake"),
    TextRegion("r2", (10, 110, 200, 140), "Total 87.20", 0.96, "fake"),
]


class FakeLLM:
    """Agente: valida en el primer turno. Directo (sin tools): responde JSON."""

    def __init__(self, invoice_number: str = "9518") -> None:
        self.invoice_number = invoice_number

    def chat(self, messages: Sequence[Mapping[str, Any]], tools: Any = None) -> LLMResponse:
        usage = {"prompt_tokens": 50, "completion_tokens": 5}
        fields = {
            "invoice_number": self.invoice_number,
            "issue_date": "2026-11-20",
            "total": 87.2,
            "currency": "USD",
        }
        if tools is None:
            return LLMResponse(content=json.dumps({**fields, "vendor": None}), usage=usage)
        content = messages[1]["content"]
        text = content if isinstance(content, str) else content[0]["text"]
        invoice = {
            "document_id": json.loads(text)["document_id"],
            "document_type": "invoice",
            **fields,
            "extraction": {"engine": "fake-llm", "confidence": 0.9},
        }
        call = ToolCall("c1", "validate_invoice", {"invoice": invoice})
        return LLMResponse(tool_calls=(call,), usage=usage)


def _mirror(tmp_path: pathlib.Path, n_docs: int = 3) -> pathlib.Path:
    root = tmp_path / "mirror"
    docs = root / "corpus" / "v1" / "documents"
    docs.mkdir(parents=True)
    rows = []
    for i in range(n_docs):
        buf = io.BytesIO()
        Image.new("RGB", (300 + i, 200), "white").save(buf, format="PNG")
        raw = buf.getvalue()
        (docs / f"photo-{i}.png").write_bytes(raw)
        rows.append(
            _meta(f"photo-{i}", "photo", sha256=hashlib.sha256(raw).hexdigest(), expected=EXPECTED)
        )
    (root / "corpus" / "v1" / "metadata.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    return root


def _engines(llm: Any = None, ocr: Any = None) -> Any:
    def factory(*, with_e00: bool, need_llm: bool) -> Engines:
        meter = UsageMeter(llm or FakeLLM()) if need_llm else None
        return Engines(
            ocr=CachedEngine(ocr or FakeOCR(REGIONS)),
            e01=CachedEngine(FakeOCR([])),
            e00=None,
            llm=meter,
            policy_threshold=0.75,
        )

    return factory


def test_main_end_to_end_with_local_mirror(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    mirror = _mirror(tmp_path)
    split_file = tmp_path / "split.json"
    source = f"local:{mirror}"
    assert ds03.main(["--source", source, "--write-split", str(split_file)]) == 0

    out = tmp_path / "out"
    ocr = FakeOCR(REGIONS)
    argv = [
        "--source", source, "--split-file", str(split_file), "--split", "all",
        "--variants", "regex,hybrid,vlm_agent_xcheck,vlm_direct",
        "--runs", "2", "--out", str(out), "--n-bootstrap", "50",
    ]  # fmt: skip
    assert ds03.main(argv, engines_factory=_engines(ocr=ocr)) == 0

    records = [json.loads(line) for line in (out / "records.jsonl").read_text("utf-8").splitlines()]
    # regex una vez; las 3 variantes con LLM, 2 repeticiones; 3 documentos.
    assert len(records) == 3 * (1 + 3 * 2)
    # OCR compartido: una deteccion por documento para todas las variantes.
    assert ocr.calls == 3
    llm_rows = [r for r in records if r["variant"] != "regex"]
    assert all(r["correct_key_fields"] for r in llm_rows)
    assert all(r["prompt_tokens"] == 50 * r["llm_calls"] for r in llm_rows)
    xcheck = [r for r in records if r["variant"] == "vlm_agent_xcheck"]
    assert all(r["unsupported_fields"] == [] and not r["needs_review"] for r in xcheck)
    direct = [r for r in records if r["variant"] == "vlm_direct"]
    assert all(r["llm_calls"] == 1 and r["schema_valid"] for r in direct)

    summary = json.loads((out / "summary.json").read_text("utf-8"))
    hybrid = summary["variants"]["hybrid"]
    assert hybrid["key_fields_all_correct"]["mean"] == 1.0
    assert hybrid["run_stability"] == 1.0
    assert hybrid["review"]["auto_accept_precision"] == 1.0
    assert summary["config"]["split_sha256"] == split_digest(json.loads(split_file.read_text()))
    assert [c["variant"] for c in summary["comparisons"]] == [
        "hybrid", "vlm_agent_xcheck", "vlm_direct"
    ]  # fmt: skip
    markdown = (out / "summary.md").read_text("utf-8")
    assert "`vlm_agent_xcheck`" in markdown and "McNemar" in markdown
    dumped = (out / "records.jsonl").read_text("utf-8") + json.dumps(summary)
    assert "base64" not in dumped and "data:image" not in dumped
    assert "resultados en" in capsys.readouterr().out


def test_cross_check_catches_a_wrong_number_end_to_end(tmp_path: pathlib.Path) -> None:
    mirror = _mirror(tmp_path, n_docs=1)
    split_file = tmp_path / "split.json"
    ds03.main(["--source", f"local:{mirror}", "--write-split", str(split_file)])
    out = tmp_path / "out"
    argv = [
        "--source",
        f"local:{mirror}",
        "--split-file",
        str(split_file),
        "--split",
        "all",
        "--variants",
        "hybrid,hybrid_xcheck",
        "--out",
        str(out),
        "--n-bootstrap",
        "10",
    ]
    assert ds03.main(argv, engines_factory=_engines(llm=FakeLLM("058"))) == 0
    rows = {
        json.loads(line)["variant"]: json.loads(line)
        for line in (out / "records.jsonl").read_text("utf-8").splitlines()
    }
    assert not rows["hybrid"]["correct_key_fields"] and not rows["hybrid"]["needs_review"]
    assert rows["hybrid_xcheck"]["needs_review"]
    assert rows["hybrid_xcheck"]["unsupported_fields"] == ["invoice_number"]
    summary = json.loads((out / "summary.json").read_text("utf-8"))
    assert summary["variants"]["hybrid"]["review"]["silent_errors"] == 1
    assert summary["variants"]["hybrid_xcheck"]["review"]["silent_errors"] == 0


def test_main_dry_run_and_argument_errors(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    mirror = _mirror(tmp_path, n_docs=2)
    split_file = tmp_path / "split.json"
    ds03.main(["--source", f"local:{mirror}", "--write-split", str(split_file)])

    def no_engines(**_: Any) -> Engines:
        raise AssertionError("dry-run no debe cargar motores")

    base = ["--source", f"local:{mirror}", "--split-file", str(split_file), "--split", "all"]
    capsys.readouterr()
    assert ds03.main([*base, "--dry-run", "--runs", "3"], engines_factory=no_engines) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["n_docs"] == 2
    assert plan["documents_x_runs"] == 2 * 1 + 2 * 3 * 3  # regex + 3 variantes LLM x 3 reps
    assert ds03.main([*base, "--variants", "nope"]) == 2
    assert ds03.main([*base, "--runs", "0"]) == 2
    assert ds03.main(["--source", "ftp://x"]) == 2


def test_llm_variant_without_llm_fails_clearly() -> None:
    engines = Engines(ocr=None, e01=None, e00=None, llm=None, policy_threshold=0.75)
    with pytest.raises(EvaluationError, match="FOUNDRY"):
        ds03.build_extractor("hybrid", engines)


def test_missing_split_file_rebuilds_and_checks_digest(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    mirror = _mirror(tmp_path, n_docs=2)
    base = ["--source", f"local:{mirror}", "--split-file", str(tmp_path / "missing.json")]
    # El espejo sintetico no es DS-03 real: la huella no coincide y se rechaza.
    assert ds03.main([*base, "--dry-run"]) == 2
    assert "ds03_v1" in capsys.readouterr().err


def test_previous_variants_pin_crop_retries_to_zero_and_crop_variant_opts_in() -> None:
    from invoice_agent.evaluation.ds03 import VARIANTS, Engines, build_extractor

    engines = Engines(ocr=object(), e01=object(), e00=None, llm=object(), policy_threshold=0.75)
    for name, spec in VARIANTS.items():
        if spec.direct:
            continue
        agent = build_extractor(name, engines)
        assert agent.max_crop_retries == (1 if name == "vlm_agent_xcheck_crop" else 0)
    crop = VARIANTS["vlm_agent_xcheck_crop"]
    assert crop.vision and crop.cross_check and crop.crop_retries == 1
