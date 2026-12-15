const API = (window.API_URL || "http://localhost:8000").replace(/\/$/, "");
const STORAGE_KEY = "anime-feed-state";

// статусы как на Shikimori; hidden - только наш «скрыть из ленты», без сигнала для модели
const STATUS_LABELS = {
  completed: "Досмотрено",
  watching: "Смотрю",
  rewatching: "Пересматриваю",
  planned: "В планах",
  on_hold: "Отложено",
  dropped: "Брошено",
  hidden: "Скрыто",
};
const TABS = ["all", "completed", "watching", "planned", "on_hold", "dropped", "hidden"];

// состояние: записи списка {anime_id, title, status, score, favourite, in_catalog}
let state = loadState();
let activeTab = "all";

function migrate(saved) {
  // старый формат: досмотренное и скрытое без статусов
  const completed = saved.history.map((item) => ({ ...item, status: "completed", score: 0, favourite: false }));
  const hidden = saved.excluded.map((item) => ({ ...item, status: "hidden", score: 0, favourite: false }));
  return { entries: [...completed, ...hidden] };
}

function loadState() {
  try {
    const saved = JSON.parse(localStorage.getItem(STORAGE_KEY));
    if (saved && Array.isArray(saved.entries)) return saved;
    if (saved && Array.isArray(saved.history) && Array.isArray(saved.excluded)) return migrate(saved);
  } catch (error) {
    // нет доступа к хранилищу или испорченные данные - начинаем с пустого списка
  }
  return { entries: [] };
}

function saveState() {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(state));
  } catch (error) {
    // хранилище недоступно: лента работает, но список не переживёт перезагрузку
  }
}

async function api(path, options = {}) {
  const response = await fetch(API + path, {
    ...options,
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
  });
  if (!response.ok) {
    // у ошибок API есть понятное detail - показываем его, иначе код ответа
    const body = await response.json().catch(() => null);
    const detail = body && typeof body.detail === "string" ? body.detail : `${response.status} ${response.statusText}`;
    throw new Error(detail);
  }
  return response.json();
}

function plural(n, one, few, many) {
  const mod10 = n % 10;
  const mod100 = n % 100;
  if (mod10 === 1 && mod100 !== 11) return one;
  if (mod10 >= 2 && mod10 <= 4 && (mod100 < 12 || mod100 > 14)) return few;
  return many;
}

// ---------- лента ----------

const PAGE_SIZE = 10;
const MAX_SHOWN = 1000; // столько API принимает в shown

// заход в ленту: что уже показано (следующие страницы его не повторяют), идёт ли загрузка, кончилась ли лента
let feedRequest = 0;
let shown = [];
let loadingMore = false;
let feedDone = false;
let moreObserver = null;

function feedBody() {
  // записи со статусом Shikimori идут в модель, скрытые - только не показывать; shown - уже показанное в этом заходе
  const listed = state.entries.filter((entry) => entry.status !== "hidden");
  const hidden = state.entries.filter((entry) => entry.status === "hidden");
  const entries = listed.map(({ anime_id, status, score, favourite }) => ({ anime_id, status, score, favourite }));
  return { entries, exclude: hidden.map((entry) => entry.anime_id), shown, k: PAGE_SIZE };
}

// лента с начала: после правки списка сбоку или при открытии страницы
async function loadFeed() {
  const requestId = ++feedRequest;
  shown = [];
  feedDone = false;
  loadingMore = false;
  const status = document.getElementById("status");
  const list = document.getElementById("feed");
  list.setAttribute("aria-busy", "true");
  if (!list.children.length) status.textContent = "Подбираем…";
  try {
    const feed = await api("/feed", { method: "POST", body: JSON.stringify(feedBody()) });
    if (requestId !== feedRequest) return; // пришёл ответ на устаревший запрос
    renderFeed(feed);
    status.textContent = "";
    watchMore();
  } catch (error) {
    if (requestId !== feedRequest) return;
    status.textContent = `Не удалось получить ленту (${error.message}). Запущен ли API на ${API}?`;
  } finally {
    if (requestId === feedRequest) list.removeAttribute("aria-busy");
  }
}

// следующая страница: уже показанное остаётся, новая учитывает всё, что отмечено на карточках
async function loadMore() {
  if (loadingMore || feedDone || !shown.length) return;
  const requestId = feedRequest;
  loadingMore = true;
  const more = document.getElementById("feed-more");
  more.textContent = "Подбираем ещё…";
  try {
    const feed = await api("/feed", { method: "POST", body: JSON.stringify(feedBody()) });
    if (requestId !== feedRequest) return; // лента уже начата заново
    appendPage(feed);
    more.textContent = feedDone ? "Это всё, что нашлось" : "";
  } catch (error) {
    if (requestId !== feedRequest) return;
    more.textContent = `Не удалось подгрузить (${error.message})`;
    feedDone = true; // не повторяем запрос в цикле; лента начнётся заново после правки списка
  } finally {
    if (requestId === feedRequest) {
      loadingMore = false;
      if (!feedDone) watchMore();
    }
  }
}

function setupInfiniteScroll() {
  // метка под лентой: как только она близко к экрану - грузим следующую страницу
  moreObserver = new IntersectionObserver((seen) => {
    if (seen.some((item) => item.isIntersecting)) loadMore();
  }, { rootMargin: "800px 0px" });
  watchMore();
}

function watchMore() {
  // наблюдатель сообщает только о смене «видно / не видно»: если метка так и осталась у экрана
  // после новой страницы, заново начатое наблюдение сразу сообщит о ней ещё раз
  const sentinel = document.getElementById("feed-more");
  moreObserver.unobserve(sentinel);
  moreObserver.observe(sentinel);
}

const KINDS = { tv: "Сериал", movie: "Фильм", ova: "OVA", ona: "ONA", special: "Спешл", tv_special: "Спешл" };

function describe(anime) {
  const parts = [];
  if (anime.kind) parts.push(KINDS[anime.kind] || anime.kind);
  if (anime.year) parts.push(anime.year);
  if (anime.episodes && anime.episodes > 1) parts.push(`${anime.episodes} эп.`);
  if (anime.genres) parts.push(anime.genres.split(", ").slice(0, 2).join(", "));
  return parts.join(" · ");
}

function renderCard(template, item) {
  const anime = item.anime;
  const card = template.content.firstElementChild.cloneNode(true);
  const poster = card.querySelector(".feed-card__poster");
  poster.href = anime.url;
  poster.setAttribute("aria-label", `${anime.title} на Shikimori`);
  card.querySelector(".feed-card__fallback").textContent = anime.title;

  // нет постера или он не загрузился - показываем название на фоне; в карточке постер крупнее превью
  const image = card.querySelector("img");
  const posterUrl = anime.poster_main_url || anime.poster_url;
  if (posterUrl) {
    image.src = posterUrl;
    image.addEventListener("error", () => poster.classList.add("is-missing"));
  } else {
    poster.classList.add("is-missing");
  }

  card.querySelector(".feed-card__title").textContent = anime.title;
  card.querySelector(".feed-card__meta").textContent = describe(anime);
  card.querySelector(".feed-card__reason").textContent = item.reason;

  // кнопки карточки ставят статус: карточка остаётся на месте, сигнал уйдёт в следующие страницы
  const buttons = card.querySelectorAll("[data-status]");
  for (const button of buttons) {
    button.addEventListener("click", () => {
      setEntry(anime, { status: button.dataset.status }, false);
      markCard(card, button.dataset.status);
    });
  }
  return card;
}

function markCard(card, status) {
  // отмеченная карточка тускнеет и подписывает статус; нажатая кнопка - нажата
  card.classList.add("is-marked");
  card.querySelector(".feed-card__mark").textContent = STATUS_LABELS[status];
  for (const button of card.querySelectorAll("[data-status]")) {
    button.setAttribute("aria-pressed", String(button.dataset.status === status));
  }
}

function renderFeed(feed) {
  const personal = feed.strategy === "personal";
  document.getElementById("feed-title").textContent = personal ? "Ваша лента" : "Популярное";
  const badge = document.getElementById("feed-strategy");
  badge.hidden = false;
  badge.textContent = personal
    ? `по ${feed.history_used} ${plural(feed.history_used, "понравившемуся", "понравившимся", "понравившимся")}`
    : "пока без понравившегося";

  const list = document.getElementById("feed");
  list.replaceChildren();
  document.getElementById("feed-more").textContent = "";
  appendPage(feed);
}

function appendPage(feed) {
  // карточки страницы в конец ленты; короткая страница - кандидаты кончились
  const list = document.getElementById("feed");
  const template = document.getElementById("card-template");
  const cards = feed.items.map((item) => renderCard(template, item));
  list.append(...cards);
  shown.push(...feed.items.map((item) => item.anime.anime_id));
  feedDone = feed.items.length < PAGE_SIZE || shown.length >= MAX_SHOWN;
}

// ---------- список ----------

function setEntry(anime, changes, reload = true) {
  // запись обновляется на месте; новой записи по умолчанию - досмотрено без оценки
  const index = state.entries.findIndex((entry) => entry.anime_id === anime.anime_id);
  const base = index >= 0
    ? state.entries[index]
    : { anime_id: anime.anime_id, title: anime.title, status: "completed", score: 0, favourite: false, in_catalog: true };
  const entry = { ...base, ...changes };
  if (index >= 0) state.entries[index] = entry;
  else state.entries.push(entry);
  saveState();
  renderEntries();
  if (reload) loadFeed();
}

function removeEntry(animeId) {
  state.entries = state.entries.filter((entry) => entry.anime_id !== animeId);
  saveState();
  renderEntries();
  loadFeed();
}

function renderTabs() {
  const tabs = document.getElementById("status-tabs");
  const counts = { all: state.entries.length };
  for (const entry of state.entries) counts[entry.status] = (counts[entry.status] || 0) + 1;
  // пересматриваемое считаем вместе со «смотрю»
  counts.watching = (counts.watching || 0) + (counts.rewatching || 0);

  const buttons = TABS.filter((tab) => tab === "all" || counts[tab]).map((tab) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "tab";
    button.setAttribute("aria-pressed", String(tab === activeTab));
    button.textContent = `${tab === "all" ? "Все" : STATUS_LABELS[tab]} ${counts[tab] || 0}`;
    button.addEventListener("click", () => {
      activeTab = tab;
      renderEntries();
    });
    return button;
  });
  tabs.replaceChildren(...buttons);
}

function renderEntry(template, entry) {
  const row = template.content.firstElementChild.cloneNode(true);
  const title = row.querySelector(".entry__title");
  title.textContent = entry.title;
  title.title = entry.in_catalog === false ? `${entry.title} - нет в каталоге модели, только не показываем` : entry.title;
  row.classList.toggle("is-outside", entry.in_catalog === false);

  // статус и оценка меняются прямо в строке
  const status = row.querySelector(".entry__status");
  status.value = entry.status;
  status.addEventListener("change", () => setEntry(entry, { status: status.value }));
  const score = row.querySelector(".entry__score");
  score.value = String(entry.score || 0);
  score.addEventListener("change", () => setEntry(entry, { score: Number(score.value) }));

  // избранное и удаление
  const favourite = row.querySelector(".entry__favourite");
  favourite.setAttribute("aria-pressed", String(Boolean(entry.favourite)));
  favourite.setAttribute("aria-label", entry.favourite ? `Убрать «${entry.title}» из избранного` : `Добавить «${entry.title}» в избранное`);
  favourite.addEventListener("click", () => setEntry(entry, { favourite: !entry.favourite }));
  const remove = row.querySelector(".entry__remove");
  remove.setAttribute("aria-label", `Убрать «${entry.title}» из списка`);
  remove.addEventListener("click", () => removeEntry(entry.anime_id));
  return row;
}

function renderEntries() {
  renderTabs();
  const matches = (entry) => activeTab === "all" || entry.status === activeTab || (activeTab === "watching" && entry.status === "rewatching");
  // свежие записи сверху
  const shown = state.entries.filter(matches).reverse();
  const template = document.getElementById("entry-template");
  const rows = shown.map((entry) => renderEntry(template, entry));
  document.getElementById("entries").replaceChildren(...rows);
  document.getElementById("entries-empty").hidden = state.entries.length > 0;
}

// ---------- импорт с Shikimori ----------

function setupImport() {
  const form = document.getElementById("import");
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const nickname = document.getElementById("nickname").value.trim();
    if (!nickname) return;
    const status = document.getElementById("import-status");
    const button = document.getElementById("import-button");
    button.disabled = true;
    status.textContent = "Загружаем список…";
    try {
      const result = await api(`/shikimori/${encodeURIComponent(nickname)}/list`);
      mergeImported(result.entries);
      const inCatalog = result.entries.filter((entry) => entry.in_catalog).length;
      status.textContent = `Загружено ${result.entries.length} ${plural(result.entries.length, "запись", "записи", "записей")}, `
        + `в каталоге модели ${inCatalog}.`;
    } catch (error) {
      status.textContent = `Не получилось: ${error.message}`;
    } finally {
      button.disabled = false;
    }
  });
}

function mergeImported(imported) {
  // импорт важнее ручных записей того же аниме; скрытые вручную остаются скрытыми
  const byId = new Map(state.entries.map((entry) => [entry.anime_id, entry]));
  for (const entry of imported) {
    const current = byId.get(entry.anime_id);
    if (current && current.status === "hidden") continue;
    byId.set(entry.anime_id, entry);
  }
  state.entries = [...byId.values()];
  activeTab = "all";
  saveState();
  renderEntries();
  loadFeed();
}

// ---------- поиск ----------

let searchTimer = null;
let searchRequest = 0;
let active = -1;

function closeResults() {
  const input = document.getElementById("search");
  document.getElementById("results").hidden = true;
  input.setAttribute("aria-expanded", "false");
  input.removeAttribute("aria-activedescendant");
  active = -1;
}

function highlight(index) {
  const options = [...document.querySelectorAll("#results li[role='option']")];
  if (!options.length) return;
  active = (index + options.length) % options.length;
  options.forEach((option, i) => option.setAttribute("aria-selected", String(i === active)));
  options[active].scrollIntoView({ block: "nearest" });
  document.getElementById("search").setAttribute("aria-activedescendant", options[active].id);
}

function setupSearch() {
  const input = document.getElementById("search");

  input.addEventListener("input", () => {
    clearTimeout(searchTimer);
    const query = input.value.trim();
    if (!query) {
      closeResults();
      return;
    }
    // ждём паузу в наборе, чтобы не слать запрос на каждую букву
    searchTimer = setTimeout(() => runSearch(query), 250);
  });

  input.addEventListener("keydown", (event) => {
    const results = document.getElementById("results");
    if (event.key === "Escape") closeResults();
    if (results.hidden) return;
    if (event.key === "ArrowDown") { event.preventDefault(); highlight(active + 1); }
    if (event.key === "ArrowUp") { event.preventDefault(); highlight(active - 1); }
    if (event.key === "Enter") {
      event.preventDefault();
      const options = results.querySelectorAll("li[role='option']");
      const chosen = options[Math.max(active, 0)];
      if (chosen) chosen.click();
    }
  });

  document.addEventListener("click", (event) => {
    if (!event.target.closest(".search")) closeResults();
  });
}

function resultRow(anime, index) {
  const row = document.createElement("li");
  row.id = `result-${index}`;
  row.setAttribute("role", "option");
  row.setAttribute("aria-selected", "false");
  let picture;
  if (anime.poster_url) {
    picture = document.createElement("img");
    picture.alt = "";
    picture.referrerPolicy = "no-referrer";
    picture.src = anime.poster_url;
  } else {
    picture = document.createElement("span");
    picture.className = "results__ph";
  }
  const text = document.createElement("div");
  const name = document.createElement("span");
  name.textContent = anime.title;
  const meta = document.createElement("small");
  meta.textContent = [anime.name !== anime.title ? anime.name : null, anime.year].filter(Boolean).join(" · ");
  text.append(name, meta);
  row.append(picture, text);

  // выбранное добавляется как досмотренное; статус и оценку можно поменять в списке
  row.addEventListener("click", () => {
    setEntry(anime, {});
    const input = document.getElementById("search");
    input.value = "";
    closeResults();
    input.focus();
  });
  return row;
}

async function runSearch(query) {
  const requestId = ++searchRequest;
  const input = document.getElementById("search");
  const results = document.getElementById("results");
  try {
    const found = await api(`/anime/search?q=${encodeURIComponent(query)}&limit=10`);
    if (requestId !== searchRequest) return;
    active = -1;
    const rows = found.map((anime, index) => resultRow(anime, index));
    if (!found.length) {
      const empty = document.createElement("li");
      empty.className = "is-empty";
      empty.textContent = "В каталоге такого нет";
      rows.push(empty);
    }
    results.replaceChildren(...rows);
    results.hidden = false;
    input.setAttribute("aria-expanded", "true");
  } catch (error) {
    if (requestId !== searchRequest) return;
    const failed = document.createElement("li");
    failed.className = "is-empty";
    failed.textContent = `Поиск недоступен (${error.message})`;
    results.replaceChildren(failed);
    results.hidden = false;
  }
}

// ---------- старт ----------

document.getElementById("reset").addEventListener("click", () => {
  state = { entries: [] };
  activeTab = "all";
  saveState();
  renderEntries();
  loadFeed();
});

// ?history=1,30,47 - открыть ленту с этим досмотренным (ссылка для демо); иначе - сохранённое в браузере
async function historyFromUrl() {
  const raw = new URLSearchParams(location.search).get("history");
  if (!raw) return;
  const ids = raw.split(",").map((part) => Number(part.trim())).filter(Number.isInteger).slice(0, 50);
  const cards = await Promise.all(ids.map((id) => api(`/anime/${id}`).catch(() => null)));
  const known = cards.filter(Boolean);
  if (!known.length) return;
  const entries = known.map((anime) => ({ anime_id: anime.anime_id, title: anime.title, status: "completed", score: 0, favourite: false, in_catalog: true }));
  state = { entries };
  saveState();
}

async function start() {
  setupSearch();
  setupImport();
  setupInfiniteScroll();
  try {
    await historyFromUrl();
  } catch (error) {
    // API недоступен: покажем сохранённое, а loadFeed напишет, что не так
  }
  renderEntries();
  loadFeed();
}

start();
