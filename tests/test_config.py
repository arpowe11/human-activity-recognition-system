from har.config import Config


def test_paths_resolve_under_repo_root():
    assert Config.PROJECT_ROOT.is_dir()
    assert Config.DATA_RAW == Config.PROJECT_ROOT / "data" / "raw"
    assert Config.DATA_ZIPS == Config.PROJECT_ROOT / "data" / "zips"
    assert Config.DATA_INTERIM == Config.PROJECT_ROOT / "data" / "interim"
    assert Config.ARTIFACTS == Config.PROJECT_ROOT / "artifacts"
    assert Config.FIGURES_DIR == Config.ARTIFACTS / "figures"
    assert Config.RESULTS_DIR == Config.ARTIFACTS / "results"
