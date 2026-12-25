import re
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
from huggingface_hub import snapshot_download
from tokenizers import Tokenizer

from core import config
from training.s2_candidates.config import SBERT_BATCH_SIZE, SBERT_REPO, SBERT_REVISION, SBERT_WEIGHTS


def model_files() -> Path:
    """Загружает токенизатор и квантованные веса MiniLM фиксированной ревизии."""
    folder = config.RAW / f"sbert_{SBERT_REVISION[:8]}"
    files = ["tokenizer.json", SBERT_WEIGHTS]

    # Повторный запуск с полным локальным комплектом работает без сети.
    if not all((folder / name).is_file() for name in files):
        snapshot_download(repo_id=SBERT_REPO, revision=SBERT_REVISION, local_dir=folder, allow_patterns=files)
    return folder


def descriptions(items: np.ndarray) -> pd.Series:
    """Очищает описания Shikimori и выравнивает их по каталогу EASE.

    :param items: ID аниме в порядке строк матрицы EASE.
    :returns: Тексты с индексом anime_id, пустая строка при отсутствии описания.
    """
    # Не допускаем неоднозначного сопоставления текстов и тайтлов.
    anime = pd.read_csv(config.SOURCE / "anime.csv", usecols=["anime_id", "description"])
    indexed = anime.set_index("anime_id")
    if not indexed.index.is_unique:
        raise ValueError("Повтор anime_id в каталоге описаний")

    # Сохраняем видимый текст ссылок, удаляем разметку и идентификаторы.
    texts = indexed.description.reindex(items).fillna("")
    markup = re.compile(r"\[/?[a-zA-Z][^\]]*\]|<[^>]+>")
    plain = texts.str.replace(markup, " ", regex=True)
    return plain.str.replace(r"\s+", " ", regex=True).str.strip()


def pool_tokens(hidden: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Усредняет векторы реальных токенов и приводит строки к единичной длине.

    :param hidden: Выход энкодера формы (батч, токены, 384).
    :param mask: Маска токенов формы (батч, токены), ноль означает заполнение.
    :returns: Матрица нормированных векторов описаний.
    """
    # Исключаем заполнение при усреднении.
    active = mask.astype(np.float32)
    totals = np.einsum("btd,bt->bd", hidden, active)
    lengths = active.sum(axis=1, keepdims=True)
    means = totals / np.maximum(lengths, 1)

    # Нулевой вектор оставляем нулевым.
    norms = np.linalg.norm(means, axis=1, keepdims=True)
    return means / np.maximum(norms, 1e-12)


def encode(texts: pd.Series) -> np.ndarray:
    """Кодирует непустые описания пакетами с ограничением токенизатора в 128 токенов.

    :param texts: Описания в порядке каталога.
    :returns: Матрица размера (число аниме, 384), пустые тексты имеют нулевые строки.
    """
    # Ограничиваем число потоков, пока на том же компьютере работает сборщик.
    folder = model_files()
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    encoder = tokenizer.compile()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(folder / SBERT_WEIGHTS), options, providers=["CPUExecutionProvider"])

    # Группируем похожие длины, чтобы сократить число токенов заполнения.
    vectors = np.zeros((len(texts), 384), dtype=np.float32)
    lengths = texts.str.len().to_numpy()
    positions = np.argsort(lengths, kind="stable")
    positions = positions[lengths[positions] > 0]

    # Возвращаем каждый пакет на исходные позиции в каталоге.
    for offset in range(0, len(positions), SBERT_BATCH_SIZE):
        batch = positions[offset:offset + SBERT_BATCH_SIZE]
        sentences = texts.iloc[batch].tolist()
        tokens = encoder.encode_batch(sentences)
        mask = np.array([token.attention_mask for token in tokens], dtype=np.int64)
        inputs = {
            "input_ids": np.array([token.ids for token in tokens], dtype=np.int64),
            "attention_mask": mask,
            "token_type_ids": np.array([token.type_ids for token in tokens], dtype=np.int64),
        }
        hidden = session.run(["last_hidden_state"], inputs)[0]
        vectors[batch] = pool_tokens(hidden, mask)
    return vectors


def catalog_vectors(items: np.ndarray, folder: Path) -> np.ndarray:
    """Переиспользует эмбеддинги только для тех же текстов, порядка ID и ревизии.

    :param items: Тайтлы в порядке каталога EASE.
    :param folder: Директория результатов E28.1.
    :returns: Матрица из 384 признаков на тайтл.
    """
    # Сравниваем входы по содержимому, чтобы не перепутать каталоги при расширении.
    path = folder / "vectors.npz"
    texts = descriptions(items)
    strings = texts.to_numpy(dtype=str)
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            same_items = np.array_equal(saved["items"], items)
            same_texts = np.array_equal(saved["texts"], strings)
            same_revision = np.array_equal(saved["revision"], SBERT_REVISION)
            if same_items and same_texts and same_revision:
                return saved["vectors"]

    # Публикуем файл только после полного расчёта.
    vectors = encode(texts)
    temporary = folder / "vectors.partial.npz"
    np.savez(temporary, items=items, vectors=vectors, revision=SBERT_REVISION, texts=strings)
    temporary.replace(path)
    return vectors
