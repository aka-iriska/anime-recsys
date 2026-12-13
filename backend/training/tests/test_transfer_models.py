import numpy as np
from scipy.sparse import csr_matrix

from core.settings import RETRIEVAL
from training.retrieval import ease, negatives, prior_als


def random_binary(n_users=40, n_items=12, density=0.3, seed=0):
    """Случайная бинарная матрица пользователь × аниме."""
    rng = np.random.default_rng(seed)
    dense = (rng.random((n_users, n_items)) < density).astype(np.float32)
    return csr_matrix(dense)


def test_ease_without_prior_is_classic():
    """Без априора решение совпадает с формулой Steck: B = I - P·diag(1 / diag(P))."""
    gram = ease.gram_matrix(random_binary())
    weights = ease.fit_ease(gram, 5.0)

    inverse = np.linalg.inv(gram + 5.0 * np.eye(len(gram)))
    classic = np.eye(len(gram)) - inverse / np.diag(inverse)[None, :]
    np.fill_diagonal(classic, 0.0)

    assert np.allclose(weights, classic, atol=1e-5)
    assert np.allclose(np.diag(weights), 0.0)


def test_ease_strong_prior_returns_prior():
    """При огромной силе априора веса совпадают с B0 вне диагонали."""
    gram = ease.gram_matrix(random_binary())
    rng = np.random.default_rng(1)
    prior = rng.normal(size=gram.shape)
    np.fill_diagonal(prior, 0.0)

    weights = ease.fit_ease(gram, 1e9, prior=prior)

    assert np.allclose(weights, prior, atol=1e-3)


def test_ease_column_strengths_match_separate_fits():
    """Вектор λ по столбцам даёт те же столбцы, что отдельные решения с каждой λ."""
    gram = ease.gram_matrix(random_binary())
    strengths = np.where(np.arange(len(gram)) < 6, 2.0, 30.0)

    mixed = ease.fit_ease(gram, strengths)
    low = ease.fit_ease(gram, 2.0)
    high = ease.fit_ease(gram, 30.0)

    assert np.allclose(mixed[:, :6], low[:, :6], atol=1e-5)
    assert np.allclose(mixed[:, 6:], high[:, 6:], atol=1e-5)


def test_user_step_matches_e12_fold_in():
    """Шаг по пользователю в iALS с априором - та же формула, что fold-in E12."""
    rng = np.random.default_rng(2)
    items = rng.normal(size=(12, 4))
    confidence = 2.0
    negative_value = -confidence / RETRIEVAL.alpha
    row = csr_matrix(np.array([[1, 0, 1, negative_value, 0, 1, 0, 0, negative_value, 0, 0, 1]], dtype=np.float32))

    by_solver = prior_als.solve_rows(row, items, None, np.zeros(1))[0]

    variant = negatives.Variant("c=2", margin=0.0, confidence=confidence)
    gram = items.T @ items
    by_fold_in = negatives.fold_in(items, gram, np.array([0, 2, 5, 11]), np.array([3, 8]), variant)

    assert np.allclose(by_solver, by_fold_in, atol=1e-8)


def test_strong_item_prior_keeps_prior_vectors():
    """При огромной силе априора векторы аниме остаются априорными."""
    matrix = random_binary(n_users=30, n_items=10)
    rng = np.random.default_rng(3)
    prior = rng.normal(size=(10, 4))

    _, items = prior_als.fit_prior_als(matrix, 4, item_prior=prior, prior_strength=1e9, iterations=3)

    assert np.allclose(items, prior, atol=1e-4)
