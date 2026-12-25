
from core.settings import RERANK

K = RERANK.feed_length  # длина ленты
FRANCHISE_LIMITS = (None, 3, 2, 1)  # сколько аниме одной франшизы разрешаем в ленте
POPULARITY_WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)  # сила штрафа за популярность
