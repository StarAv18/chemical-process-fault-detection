"""Unit & integration tests for Milestone 0 data audit (Readme parsing, Braatz TEP, WAF, schema)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch
import urllib.error

import numpy as np
import pandas as pd
import pytest

from src.m0_data_audit import (
    attempt_small_file_download,
    audit_braatz_tep_dir,
    audit_tabular_sample,
    compute_storage_summary,
    load_braatz_dat_matrix,
    load_config,
    parse_dtu_readme,
    run_audit,
    sha256_file,
)


def _sample_metadata() -> dict:
    return {
        "title": "Tennessee Eastman Reference Data for Fault-Detection and Decision Support Systems",
        "doi": "10.11583/DTU.13385936.v1",
        "size": 142760638021,
        "files": [
            {"id": 26003087, "name": "TEP_Mode1.h5", "size": 23924710848, "supplied_md5": "abc"},
            {"id": 26003162, "name": "TEP_Mode2.h5", "size": 23897125720, "supplied_md5": "def"},
            {"id": 26775368, "name": "Readme.html", "size": 8493, "supplied_md5": "ghi"},
        ],
    }


def _synthetic_tep_fixture(n_steps: int = 20, fault_onset_step: int = 10) -> pd.DataFrame:
    """Create a small in-memory synthetic schema fixture strictly for unit testing."""
    rng = np.random.default_rng(42)
    data: dict[str, object] = {
        "run_id": [1] * n_steps,
        "mode": [1] * n_steps,
        "time_min": np.arange(n_steps, dtype=float) * 3.0,
        "fault_id": [0 if i < fault_onset_step else 1 for i in range(n_steps)],
    }
    for i in range(1, 42):
        data[f"XMEAS({i})"] = rng.normal(loc=0.0, scale=1.0, size=n_steps)
    for j in range(1, 12):
        data[f"XMV({j})"] = rng.normal(loc=50.0, scale=0.5, size=n_steps)
    return pd.DataFrame(data)


def test_load_m0_config() -> None:
    cfg = load_config(Path("configs/m0_data_audit.yaml"))
    assert cfg["milestone"] == "M0"
    assert cfg["audit_options"]["allow_full_archive_download"] is False
    assert cfg["dtu_dataset"]["expected_sampling_minutes"] == 3
    assert cfg["tep_benchmark"]["name"] == "braatz_tep"


def test_compute_storage_summary_exact_arithmetic() -> None:
    summary = compute_storage_summary(_sample_metadata(), faults_per_mode=28, repetitions_per_fault=500)
    assert summary["total_bytes"] == 142760638021
    assert summary["total_gib"] == 132.96
    assert summary["mode_files_count"] == 2
    assert summary["nominal_fault_runs_per_mode"] == 14000
    mode1_row = next(r for r in summary["files"] if r["name"] == "TEP_Mode1.h5")
    assert mode1_row["upper_bound_mib_per_fault_run"] == pytest.approx(
        (23924710848 / 14000) / (1024 ** 2), rel=1e-3
    )


def test_parse_dtu_readme_real_file() -> None:
    readme_path = Path("data/raw/Readme.html")
    assert readme_path.exists(), "data/raw/Readme.html must be present for M0"
    parsed = parse_dtu_readme(readme_path)
    assert parsed["status"] == "PARSED"
    assert parsed["size_bytes"] == 8493
    assert "Processdata_Labels" in parsed["hdf5_root_datasets"]
    assert "SingleFault" in parsed["mode_subgroups"]
    assert "ModeTransition" in parsed["mode_subgroups"]
    assert "SpVariation" in parsed["mode_subgroups"]
    assert "SimulationCompleted" in parsed["outcome_groups"]
    assert "processdata" in parsed["per_run_datasets"]
    assert parsed["simulator_credit"] == "Bathelt, 2015"
    assert parsed["license"] == "CC0"


def test_size_guardrail_blocks_large_download(tmp_path: Path) -> None:
    attempt = attempt_small_file_download(
        url="https://example.com/TEP_Mode1.h5",
        dest_path=tmp_path / "TEP_Mode1.h5",
        expected_size_bytes=23924710848,
        max_mb=35.0,
    )
    assert attempt.status == "SKIPPED_SIZE_GUARDRAIL"
    assert not (tmp_path / "TEP_Mode1.h5").exists()


def test_waf_202_and_403_handled_gracefully(tmp_path: Path) -> None:
    class _FakeWafResp:
        status = 202
        headers = {"x-amzn-waf-action": "challenge"}

        def read(self, _n: int = -1) -> bytes:
            return b""

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    with patch("urllib.request.urlopen", return_value=_FakeWafResp()):
        waf_res = attempt_small_file_download(
            url="https://data.dtu.dk/ndownloader/files/26775368",
            dest_path=tmp_path / "Readme.html",
            expected_size_bytes=8493,
        )
    assert waf_res.status == "BLOCKED_BY_WAF"
    assert waf_res.waf_header == "challenge"

    err_403 = urllib.error.HTTPError(
        url="https://ndownloader.figshare.com/files/26775368",
        code=403,
        msg="Forbidden",
        hdrs=None,
        fp=None,
    )
    with patch("urllib.request.urlopen", side_effect=err_403):
        err_res = attempt_small_file_download(
            url="https://ndownloader.figshare.com/files/26775368",
            dest_path=tmp_path / "Readme.html",
            expected_size_bytes=8493,
        )
    assert err_res.status == "BLOCKED_HTTP_ERROR"
    assert err_res.http_code == 403


def test_load_braatz_dat_matrix_transposes_52_by_500(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    raw = rng.normal(size=(52, 500))
    dat_path = tmp_path / "d00.dat"
    np.savetxt(dat_path, raw)
    arr, raw_shape, transposed = load_braatz_dat_matrix(dat_path)
    assert raw_shape == (52, 500)
    assert transposed is True
    assert arr.shape == (500, 52)
    assert len(sha256_file(dat_path)) == 64


def test_audit_braatz_tep_dir_real_benchmark() -> None:
    bench_dir = Path("data/raw/tep_benchmark")
    assert bench_dir.exists(), "data/raw/tep_benchmark must be staged for M0"
    res = audit_braatz_tep_dir(bench_dir, sampling_minutes=3.0, test_fault_onset_sample=161)
    assert res["status"] == "AUDITED"
    assert res["dat_file_count"] == 44
    assert res["train_runs_count"] == 22
    assert res["test_runs_count"] == 22
    assert res["total_rows"] == 31700
    assert res["feature_count"] == 52
    assert res["xmeas_count"] == 41
    assert res["xmv_count"] == 11
    assert res["missing_cells"] == 0
    assert res["non_finite_cells"] == 0
    assert res["train_test_file_overlap_count"] == 0
    assert res["transposed_files_detected"] == ["d00.dat (52, 500) -> (500, 52)"]
    assert res["test_fault_onset_sample_1based"] == 161
    assert res["test_fault_onset_hours"] == 8.0
    assert res["fortran_params"]["npts_seconds"] == 172800


def test_audit_tabular_sample_validates_schema_and_sampling() -> None:
    df = _synthetic_tep_fixture(n_steps=20, fault_onset_step=10)
    res = audit_tabular_sample(df, filename="fixture.parquet", file_format="parquet")
    assert res.n_rows == 20
    assert res.n_cols == 56
    assert len(res.detected_xmeas_cols) == 41
    assert len(res.detected_xmv_cols) == 11
    assert res.missing_cells == 0
    assert res.non_finite_cells == 0
    assert res.sampling_interval_minutes == 3.0
    assert res.sampling_interval_consistent is True
    assert res.samples_per_hour == 20.0
    assert res.fault_onset_detected is True


def test_run_audit_end_to_end_offline_cache(tmp_path: Path) -> None:
    raw_dir = tmp_path / "data" / "raw"
    bench_dir = raw_dir / "tep_benchmark"
    bench_dir.mkdir(parents=True)
    cache_path = raw_dir / "dtu_13385936_metadata.json"
    cache_path.write_text(json.dumps(_sample_metadata()), encoding="utf-8")
    (raw_dir / "Readme.html").write_text(
        Path("data/raw/Readme.html").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    rng = np.random.default_rng(1)
    np.savetxt(bench_dir / "d00.dat", rng.normal(size=(52, 500)))
    np.savetxt(bench_dir / "d00_te.dat", rng.normal(size=(960, 52)))

    cfg_path = tmp_path / "m0.yaml"
    cfg_path.write_text(
        f"""
milestone: M0
dtu_dataset:
  article_id: 13385936
  doi: "10.11583/DTU.13385936.v1"
  figshare_api_url: "https://api.figshare.com/v2/articles/13385936"
  metadata_cache_path: "{cache_path.as_posix()}"
  readme_filename: "Readme.html"
  readme_url: "https://data.dtu.dk/ndownloader/files/26775368"
  expected_faults: 28
  expected_repetitions_per_fault: 500
tep_benchmark:
  name: "braatz_tep"
  source_repo: "https://github.com/camaramm/tennessee-eastman-profBraatz"
  upstream_citation: "Chiang et al. (2001)"
  download_url: "https://raw.githubusercontent.com/camaramm/tennessee-eastman-profBraatz/master"
  extract_dir: "{bench_dir.as_posix()}"
  sampling_minutes: 3
  test_fault_onset_sample_1based: 161
paths:
  raw_dir: "{raw_dir.as_posix()}"
  audit_report: "{(tmp_path / 'reports' / 'm0_data_audit_report.md').as_posix()}"
  data_dictionary: "{(tmp_path / 'data' / 'DATA_DICTIONARY.md').as_posix()}"
audit_options:
  fetch_remote_metadata: false
  attempt_readme_download: false
  fetch_benchmark_dataset: false
  allow_full_archive_download: false
  max_sample_download_mb: 35
  request_timeout_seconds: 5
""",
        encoding="utf-8",
    )

    result = run_audit(cfg_path)
    assert result["metadata_source"] == "cached_only"
    assert result["readme_parsed"]["status"] == "PARSED"
    assert result["benchmark_audit"]["status"] == "AUDITED"
    assert (tmp_path / "reports" / "m0_data_audit_report.md").exists()
    assert (tmp_path / "data" / "DATA_DICTIONARY.md").exists()
