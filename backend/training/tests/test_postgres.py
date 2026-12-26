from unittest.mock import Mock

import pytest

from training.s0_data import postgres


@pytest.fixture(name="folder")
def dataset_folder(tmp_path, monkeypatch):
    """Создаёт две версии исходных файлов и исключённую папку вне источников."""
    monkeypatch.setattr(postgres.config, "DATA", tmp_path)
    for name in ("raw", "processed", "other"):
        root = tmp_path / name
        root.mkdir()
        (root / "users.csv").write_text("id,name\n1,foo\n", encoding="utf-8")

    for version in ("shikimori_v1", "shikimori_v2"):
        snapshot = tmp_path / "processed" / version
        snapshot.mkdir()
        (snapshot / "users.csv").write_text("user_id,cohort,rates_access\n1,first,ok\n", encoding="utf-8")

    monkeypatch.setattr(postgres.config, "RAW", tmp_path / "raw")
    monkeypatch.setattr(postgres.config, "PROCESSED", tmp_path / "processed")
    return tmp_path


def test_import_scope(folder):
    """Обе выгрузки поступают в одну таблицу без номера скачивания."""
    files = postgres.csv_files(None)
    assert files == [folder / "processed/shikimori_v2/users.csv"]
    first = postgres.csv_files("processed/shikimori_v1")[0]
    command = postgres.copy_command(first)
    assert command == postgres.copy_command(files[0])
    assert 'INSERT INTO public."users"' in command[-1]
    assert 'ON CONFLICT ("user_id") DO UPDATE' in command[-1]
    assert "cohort" not in command[-1]
    assert "TRUNCATE" not in str(command)
    with pytest.raises(ValueError):
        postgres.csv_files("processed/../other")


def test_csv_copy_uses_quoted_names_and_transaction(folder, monkeypatch):
    """Передаёт данные через stdin в единую транзакцию конкретной таблицы."""
    path = folder / "raw/mal/users.csv"
    path.parent.mkdir()
    path.write_text('id,"display""name"\n1,test\n', encoding="utf-8")
    execute = Mock()
    monkeypatch.setattr(postgres.subprocess, "run", execute)

    postgres.run("raw/mal")
    command = execute.call_args.args[0]
    assert "-1" in command
    assert "shikimori" in command
    assert '"display""name" text' in command[-5]
    assert 'COPY "csv_raw__mal"."users" FROM STDIN' in command[-1]
    assert execute.call_args.kwargs["stdin"].name == str(path)


def test_invalid_header_stops_before_writing(folder, monkeypatch):
    """При повторе колонки даже в последнем файле загрузка не начинается."""
    path = folder / "processed/shikimori_v2/users.csv"
    path.write_text("id,id\n", encoding="utf-8")
    execute = Mock()
    monkeypatch.setattr(postgres.subprocess, "run", execute)

    with pytest.raises(ValueError):
        postgres.run()
    execute.assert_not_called()


def test_rates(tmp_path):
    """Старые оценки не заменяют более свежие при повторе загрузки."""
    path = tmp_path / "user_anime_rates.csv"
    path.write_text("user_id,anime_id,updated_at,score\n", encoding="utf-8")

    statement = postgres.upsert_statements(path)[-1]
    assert 'ON CONFLICT ("user_id", "anime_id") DO UPDATE' in statement
    assert "EXCLUDED.updated_at::timestamptz > dest.updated_at::timestamptz" in statement
