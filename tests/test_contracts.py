import json
from pathlib import Path

ROOT = Path(__file__).parents[1]


def test_skills_exist_and_have_frontmatter():
    skills = list((ROOT / "skills").glob("*/SKILL.md"))
    assert len(skills) >= 6
    for path in skills:
        text = path.read_text(encoding="utf-8")
        assert text.startswith("---\n") and "name:" in text and "description:" in text


def test_run_artifact_has_honest_holdout_contract():
    result = json.loads((ROOT / "artifacts" / "run_metadata.json").read_text(encoding="utf-8"))
    contract = result["contract"]
    assert contract["stratified_split"] is True
    assert contract["preprocessing_inside_pipeline"] is True
    assert contract["cv_on_training_only"] is True
    assert contract["holdout_used_for_model_selection"] is False
    assert contract["baseline_included"] is True
    assert len(result["model_metrics"]) >= 5


def test_model_artifact_exists():
    assert (ROOT / "artifacts" / "model.joblib").exists()
