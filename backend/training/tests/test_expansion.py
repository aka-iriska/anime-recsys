import numpy as np
import pandas as pd
import pytest

from training.s0_data import cohort
from training.s1_protocol.timeline.expansion import freeze_cases


def test_partial_collection(tmp_path):
    """Недоступность учитывается отдельно, незавершённые файлы не считаются."""
    for kind in cohort.TABLES:
        folder = tmp_path / f"{kind}_users"
        folder.mkdir()
        (folder / "1.json").touch()
        (folder / "2.json.partial").touch()
    (folder / "2.unavailable.json").touch()
    report = cohort.audit(tmp_path, {"1", "2"})
    assert report["processed"] == 1 and not report["exported"]
    assert report[kind]["unavailable"] == 1
    (folder / "2.json").touch()
    with pytest.raises(ValueError):
        cohort.audit(tmp_path, {"1", "2"})


def test_export_requires_matching_access(tmp_path):
    """Все части и таблицы доступа должны описывать одну выборку."""
    for kind, filename in cohort.TABLES.items():
        folder = tmp_path / f"{kind}_users"
        folder.mkdir()
        (folder / "1.json").touch()
        (tmp_path / filename).touch()
        path = tmp_path / f"{kind}_access.csv"
        path.write_text("user_id,access\n1,available\n")
    assert cohort.audit(tmp_path, {"1"})["exported"]
    path.write_text("user_id,access\n1,unavailable\n")
    with pytest.raises(ValueError):
        cohort.audit(tmp_path, {"1"})


def test_reference_keeps_catalog_answers_only():
    """Фиксируются все позитивы выбранных пользователей в исходном каталоге."""
    table = pd.DataFrame({
        "user_id": [3, 1, 1, 2], "anime_id": [7, 7, 8, 7], "r": [2, 3, 1, 2],
        "part": ["history", "target", "target", "target"], "eligible": [True, True, False, True],
    })
    answers = freeze_cases(table, [1], np.array([7]))
    assert answers.values.tolist() == [[1, 7, 3]]
    with pytest.raises(ValueError):
        freeze_cases(table, [1], np.array([7, 8]))
