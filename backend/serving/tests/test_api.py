import pytest
from fastapi.testclient import TestClient

from serving.infrastructure import shikimori
from serving.infrastructure.artifacts import RANKER_ARTIFACTS, RERANK_ARTIFACTS, RETRIEVAL_ARTIFACTS

# тесты API работают на настоящих артефактах: без export их пропускаем
ARTIFACTS = [RETRIEVAL_ARTIFACTS / "retrieval.json", RANKER_ARTIFACTS / "ranker.cbm", RERANK_ARTIFACTS / "settings.json"]
HAS_ARTIFACTS = all(path.exists() for path in ARTIFACTS)
pytestmark = pytest.mark.skipif(not HAS_ARTIFACTS, reason="нет models/: uv run python -m training.main export")

HISTORY = [1, 205, 30, 47, 43]  # Cowboy Bebop, Samurai Champloo, Evangelion, Akira, Ghost in the Shell


@pytest.fixture(scope="module", name="client")
def fixture_client():
    """Клиент API с загруженными моделями (lifespan выполняется внутри with)."""
    # импорт внутри фикстуры: без артефактов модуль пропускается раньше, чем загрузится API
    from serving.api import app  # pylint: disable=import-outside-toplevel

    with TestClient(app) as test_client:
        yield test_client


def test_feed_is_personal_and_follows_rules(client):
    """Лента по истории персональная: 10 разных аниме без просмотренного, у каждого есть причина."""
    response = client.post("/feed", json={"history": HISTORY})
    assert response.status_code == 200
    body = response.json()
    assert body["strategy"] == "personal"
    assert body["history_used"] == len(HISTORY)
    ids = [item["anime"]["anime_id"] for item in body["items"]]

    # длина по настройкам правил, без повторов и без уже просмотренного
    assert len(ids) == 10
    assert len(set(ids)) == len(ids)
    assert not set(ids) & set(HISTORY)

    # у каждой позиции есть причина
    assert all(item["reason"] for item in body["items"])


def test_feed_respects_exclude_and_k(client):
    """Лента нужной длины k и без аниме из exclude."""
    first = client.post("/feed", json={"history": HISTORY, "k": 5}).json()
    shown = [item["anime"]["anime_id"] for item in first["items"]]
    assert len(shown) == 5
    second = client.post("/feed", json={"history": HISTORY, "exclude": shown, "k": 5}).json()
    again = [item["anime"]["anime_id"] for item in second["items"]]
    assert not set(again) & set(shown)


def test_next_pages_do_not_repeat_shown(client):
    """Страницы бесконечной ленты: каждая следующая - с уже показанным, без повторов и полной длины."""
    shown = []
    for _ in range(3):
        page = client.post("/feed", json={"history": HISTORY, "shown": shown}).json()
        ids = [item["anime"]["anime_id"] for item in page["items"]]
        assert len(ids) == 10
        assert not set(ids) & set(shown)
        shown.extend(ids)


def test_empty_history_gives_popular_feed(client):
    """Без истории возвращается популярная лента без ссылок на историю."""
    body = client.post("/feed", json={"history": []}).json()
    assert body["strategy"] == "popular"
    assert len(body["items"]) == 10
    assert body["items"][0]["reason_anime_id"] is None


def test_sequel_reason(client):
    """У продолжения досмотренного аниме причина «Продолжение …»."""
    # досмотрен Code Geass (1575): продолжение R2 (2904) - с причиной «Продолжение …»
    body = client.post("/feed", json={"history": [1575], "k": 20}).json()
    by_id = {item["anime"]["anime_id"]: item for item in body["items"]}
    if 2904 in by_id:
        assert by_id[2904]["reason"].startswith("Продолжение")
        assert by_id[2904]["reason_anime_id"] == 1575


def test_anime_card_and_404(client):
    """Карточка аниме из каталога находится, а неизвестное аниме даёт 404."""
    card = client.get("/anime/1").json()
    assert card["name"] == "Cowboy Bebop"
    assert card["url"].endswith("/animes/1")
    assert client.get("/anime/999999999").status_code == 404


def test_search_prefers_title_start(client):
    """Поиск ставит первыми названия, начинающиеся с запроса, а пустой запрос отклоняет."""
    results = client.get("/anime/search", params={"q": "евангелион"}).json()
    assert results
    assert results[0]["russian"].lower().startswith("евангелион")
    assert client.get("/anime/search", params={"q": ""}).status_code == 422


def test_info_has_manifests(client):
    """/info отдаёт manifest каждой папки артефактов и настройки ленты."""
    body = client.get("/info").json()
    assert set(body["artifacts"]) == {"retrieval_v0", "ranker_v0", "rerank_v0"}
    assert body["rerank"]["feed_length"] == 10


def test_entries_follow_label_policy(client):
    """Записи со статусами: позитивы строят ленту, брошенное и запланированное не показываются."""
    entries = [{"anime_id": a, "status": "completed", "score": 0} for a in HISTORY]
    entries.append({"anime_id": 1575, "status": "dropped"})
    entries.append({"anime_id": 5114, "status": "planned"})
    body = client.post("/feed", json={"entries": entries}).json()
    assert body["strategy"] == "personal"
    assert body["history_used"] == len(HISTORY)
    ids = {item["anime"]["anime_id"] for item in body["items"]}
    assert not ids & {*HISTORY, 1575, 5114}


def test_dropped_lowers_similar_anime(client):
    """Брошенное понижает похожее: лента с понижением отличается от ленты без него."""
    # первое аниме ленты по Cowboy Bebop помечаем брошенным
    entries = [{"anime_id": 1, "status": "completed"}]
    plain = client.post("/feed", json={"entries": entries, "k": 20}).json()
    first = plain["items"][0]["anime"]["anime_id"]
    entries.append({"anime_id": first, "status": "dropped"})
    recommender = client.app.state.recommender
    weight = recommender.negative_weight
    try:
        recommender.negative_weight = 0.0
        without_penalty = client.post("/feed", json={"entries": entries, "k": 20}).json()
    finally:
        recommender.negative_weight = weight
    with_penalty = client.post("/feed", json={"entries": entries, "k": 20}).json()
    ids = [item["anime"]["anime_id"] for item in with_penalty["items"]]
    assert first not in ids
    assert ids != [item["anime"]["anime_id"] for item in without_penalty["items"]]


def test_low_score_only_gives_popular_feed(client):
    """Досмотренное с низкой оценкой - не позитив: лента популярная, само аниме не показывается."""
    body = client.post("/feed", json={"entries": [{"anime_id": 1, "status": "completed", "score": 2}]}).json()
    assert body["strategy"] == "popular"
    assert 1 not in {item["anime"]["anime_id"] for item in body["items"]}


def test_import_list(client, monkeypatch):
    """Импорт по нику: название из Shikimori для аниме вне каталога, избранное отмечено."""
    known = shikimori.ImportedRate(1, "Ковбой Бибоп", "completed", 10)
    unknown = shikimori.ImportedRate(999999999, "Нет в каталоге", "planned", 0)
    rates = [known, unknown]
    monkeypatch.setattr(shikimori, "user_rates", lambda nickname, settings: rates)
    monkeypatch.setattr(shikimori, "favourite_anime", lambda nickname, settings: {1})
    body = client.get("/shikimori/someone/list").json()
    assert body["nickname"] == "someone"
    first, second = body["entries"]
    assert first["favourite"] and first["in_catalog"] and first["score"] == 10
    assert not second["in_catalog"] and second["title"] == "Нет в каталоге"


def test_import_unknown_user(client, monkeypatch):
    """Неизвестный ник - 404."""
    def missing(nickname, settings):
        """Shikimori ответил 404."""
        raise shikimori.UserNotFound(nickname)

    monkeypatch.setattr(shikimori, "user_rates", missing)
    response = client.get("/shikimori/nobody/list")
    assert response.status_code == 404
    assert response.json()["detail"] == "На Shikimori нет открытого списка у «nobody»"


def test_import_favourites_unavailable(client, monkeypatch):
    """Сбой загрузки избранного возвращает 502 даже при доступном списке."""

    def unavailable(nickname, settings):
        """Имитирует недоступность избранного на Shikimori."""
        raise shikimori.ShikimoriUnavailable("HTTP 503")

    # Первый запрос проходит, второй завершается ошибкой.
    monkeypatch.setattr(shikimori, "user_rates", lambda nickname, settings: [])
    monkeypatch.setattr(shikimori, "favourite_anime", unavailable)

    response = client.get("/shikimori/someone/list")
    assert response.status_code == 502
    assert response.json()["detail"] == "Shikimori не ответил: HTTP 503"
