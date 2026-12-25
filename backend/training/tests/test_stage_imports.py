from __future__ import annotations

import re
from pathlib import Path

STAGES_ROOT = Path(__file__).resolve().parents[1] / "src" / "training"
STAGE_IMPORT_RE = re.compile(r"from training\.s(\d+)_|import training\.s(\d+)_")


def stage_number(name: str) -> int:
    """Номер этапа из имени папки вида s3_ranker."""
    return int(name.split("_")[0][1:])


def training_stage_imports(path: Path) -> list[int]:
    """Номера этапов training, которые импортирует модуль path."""
    text = path.read_text(encoding="utf-8")
    numbers = []
    for match in STAGE_IMPORT_RE.finditer(text):
        group = match.group(1) or match.group(2)
        numbers.append(int(group))
    return numbers


def test_stage_imports_only_earlier_stages():
    """Модуль этапа sN импортирует только core, serving и свой или более ранние этапы."""
    violations = []
    for path in STAGES_ROOT.glob("s*_*/**/*.py"):
        relative = path.relative_to(STAGES_ROOT)
        own = stage_number(relative.parts[0])
        for imported in training_stage_imports(path):
            if imported > own:
                violations.append(f"{relative}: s{imported}")
    assert not violations


def test_stage_folders_exist():
    """В training ровно шесть папок этапов."""
    names = sorted(p.name for p in STAGES_ROOT.glob("s*_*") if p.is_dir())
    assert names == ["s0_data", "s1_protocol", "s2_candidates", "s3_ranker", "s4_rerank", "s5_evaluation"]
