/* StreamMatch AI — Netflix Recommender Frontend */

const appState = {
  likedIds: JSON.parse(localStorage.getItem("streammatch_likes") || "[]"),
  likedTitles: JSON.parse(localStorage.getItem("streammatch_like_titles") || "{}"),
  charts: {},
  genresLoaded: false,
};

async function api(url, options) {
  const res = await fetch(url, options);
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || "API error");
  }
  return res.json();
}

function saveLikes() {
  localStorage.setItem("streammatch_likes", JSON.stringify(appState.likedIds));
  localStorage.setItem("streammatch_like_titles", JSON.stringify(appState.likedTitles));
  document.getElementById("watchlistBadge").textContent = appState.likedIds.length;
}

function toggleLike(item) {
  const idx = appState.likedIds.indexOf(item.id);
  if (idx >= 0) {
    appState.likedIds.splice(idx, 1);
    delete appState.likedTitles[item.id];
  } else {
    appState.likedIds.push(item.id);
    appState.likedTitles[item.id] = item.title;
  }
  saveLikes();
}

function createCardElement(item) {
  const isLiked = appState.likedIds.includes(item.id);
  const card = document.createElement("div");
  card.className = "movie-card";

  const matchHtml = item.matchPct != null ? `<span class="match-badge">${item.matchPct}% Match</span>` : "";
  const reasonHtml = item.reason ? `<div class="card-reason">${item.reason}</div>` : "";

  card.innerHTML = `
    <div>
      <div class="card-top">
        <span class="type-badge">${item.type} • ${item.releaseYear}</span>
        ${matchHtml}
        <span class="imdb-badge">★ ${item.imdbScore}</span>
      </div>
      <div class="card-title">${item.title}</div>
      <div class="card-meta">${item.runtime} min • ${item.ageCertification}</div>
      <div class="card-genres">${item.genres}</div>
      <div class="card-desc">${item.description}</div>
      ${reasonHtml}
    </div>
    <div class="card-actions">
      <button class="btn-sm like-btn ${isLiked ? "liked" : ""}">${isLiked ? "♥ Liked" : "+ Like"}</button>
      <button class="btn-sm sim-btn">Similar →</button>
    </div>
  `;

  card.querySelector(".like-btn").addEventListener("click", (e) => {
    e.stopPropagation();
    toggleLike(item);
    const likedNow = appState.likedIds.includes(item.id);
    e.target.classList.toggle("liked", likedNow);
    e.target.textContent = likedNow ? "♥ Liked" : "+ Like";
  });

  card.querySelector(".sim-btn").addEventListener("click", (e) => {
    e.stopPropagation();
    switchTab("recommend");
    document.getElementById("titleInput").value = item.title;
    runTitleRecommend(item.title);
  });

  card.addEventListener("click", () => openModal(item));
  return card;
}

function renderGrid(containerId, items) {
  const el = document.getElementById(containerId);
  el.innerHTML = "";
  if (!items.length) {
    el.innerHTML = `<p style="color:#9ca3af;">No matching titles found.</p>`;
    return;
  }
  items.forEach((item) => el.appendChild(createCardElement(item)));
}

function openModal(item) {
  const modal = document.getElementById("detailModal");
  const isLiked = appState.likedIds.includes(item.id);
  document.getElementById("modalContent").innerHTML = `
    <div class="hero-eyebrow">${item.type} • ${item.releaseYear} • ${item.ageCertification}</div>
    <h2 style="font-size:1.5rem; margin-bottom:8px;">${item.title}</h2>
    <div style="color:#f5c518; font-weight:700; margin-bottom:10px;">
      ★ IMDb ${item.imdbScore} (${item.imdbVotes.toLocaleString()} votes) • Weighted: ${item.weightedRating}
    </div>
    <p style="color:#d1d5db; margin-bottom:14px; line-height:1.55;">${item.description}</p>
    <div style="font-size:0.86rem; color:#9ca3af; display:flex; flex-direction:column; gap:5px; margin-bottom:16px;">
      <div><strong>Genres:</strong> ${item.genres}</div>
      <div><strong>Countries:</strong> ${item.countries}</div>
      <div><strong>AI Taste Cluster:</strong> ${item.clusterName}</div>
      ${item.director ? `<div><strong>Director:</strong> ${item.director}</div>` : ""}
      ${item.cast ? `<div><strong>Cast:</strong> ${item.cast}</div>` : ""}
    </div>
    <div style="display:flex; gap:10px;">
      <button class="btn-red" id="modalSimBtn">Find Similar Titles</button>
      <button class="btn-ghost" id="modalLikeBtn">${isLiked ? "♥ Remove Like" : "+ Add to Watchlist"}</button>
    </div>
  `;
  modal.classList.remove("hidden");

  document.getElementById("modalSimBtn").onclick = () => {
    modal.classList.add("hidden");
    switchTab("recommend");
    document.getElementById("titleInput").value = item.title;
    runTitleRecommend(item.title);
  };
  document.getElementById("modalLikeBtn").onclick = () => {
    toggleLike(item);
    modal.classList.add("hidden");
  };
}

async function runTitleRecommend(title) {
  if (!title.trim()) return;
  const sameType = document.getElementById("sameTypeToggle").checked;
  const qualityWeight = Number(document.getElementById("qualityWeightSlider").value) / 100;
  const params = new URLSearchParams({
    title: title.trim(),
    top_k: "12",
    same_type_only: String(sameType),
    quality_weight: String(qualityWeight),
  });
  try {
    const data = await api(`/api/recommend/title?${params}`);
    const s = data.seed;
    const banner = document.getElementById("seedBanner");
    banner.classList.remove("hidden");
    banner.innerHTML = `
      <div style="display:flex; justify-content:space-between; flex-wrap:wrap; gap:10px;">
        <div>
          <div style="font-size:0.75rem; color:#e50914; font-weight:800;">SELECTED SEED TITLE</div>
          <strong style="font-size:1.15rem;">${s.title}</strong> (${s.releaseYear} • ${s.type} • ★ ${s.imdbScore})
          <div style="font-size:0.84rem; color:#9ca3af; margin-top:4px;">${s.genres} — ${s.description}</div>
        </div>
      </div>
    `;
    document.getElementById("recSectionTitle").textContent = `Because you picked "${s.title}"`;
    renderGrid("recommendGrid", data.recommendations);
  } catch (err) {
    document.getElementById("recommendGrid").innerHTML = `<p style="color:#f87171;">${err.message}</p>`;
  }
}

async function runMoodSearch(query) {
  const payload = {
    query: query.trim(),
    type_filter: document.getElementById("moodTypeSelect").value,
    min_imdb: Number(document.getElementById("moodImdbSelect").value),
    top_k: 12,
  };
  const data = await api("/api/recommend/mood", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  document.getElementById("moodResultHeading").textContent = `Top Semantic Matches for "${data.query}"`;
  renderGrid("moodGrid", data.recommendations);
}

async function loadWatchlistTab() {
  const pillsWrap = document.getElementById("likedPillsWrap");
  if (!appState.likedIds.length) {
    pillsWrap.innerHTML = `<span style="color:#9ca3af; font-size:0.85rem;">No liked titles yet — click "+ Like" on any movie or show!</span>`;
    document.getElementById("watchlistRecGrid").innerHTML = "";
    return;
  }
  pillsWrap.innerHTML = appState.likedIds
    .map((id) => `<span class="liked-pill">♥ ${appState.likedTitles[id] || id}</span>`)
    .join("");

  const data = await api("/api/recommend/watchlist", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ title_ids: appState.likedIds, top_k: 12 }),
  });
  renderGrid("watchlistRecGrid", data.recommendations);
}

async function loadCatalogTab() {
  const params = new URLSearchParams({
    search: document.getElementById("catalogSearch").value,
    type_filter: document.getElementById("catalogType").value,
    genre: document.getElementById("catalogGenre").value,
    min_imdb: document.getElementById("catalogMinImdb").value,
    sort: document.getElementById("catalogSort").value,
    limit: "24",
  });
  const data = await api(`/api/catalog?${params}`);

  if (!appState.genresLoaded) {
    const sel = document.getElementById("catalogGenre");
    sel.innerHTML = data.genres.map((g) => `<option value="${g}">${g === "All" ? "All Genres" : g}</option>`).join("");
    appState.genresLoaded = true;
  }
  document.getElementById("catalogMeta").textContent = `Showing ${data.items.length} of ${data.total.toLocaleString()} matching Netflix titles`;
  renderGrid("catalogGrid", data.items);
}

async function loadAnalyticsTab() {
  const data = await api("/api/analytics");
  const m = data.metrics;
  document.getElementById("metricHit5").textContent = `${(m.genreHitAt5 * 100).toFixed(1)}%`;
  document.getElementById("metricPrec5").textContent = `${(m.genrePrecisionAt5 * 100).toFixed(1)}%`;
  document.getElementById("metricVocab").textContent = m.vocabularySize.toLocaleString();
  document.getElementById("metricCoverage").textContent = `${m.catalogCoveragePct}%`;

  const makeChart = (key, id, cfg) => {
    if (appState.charts[key]) appState.charts[key].destroy();
    appState.charts[key] = new Chart(document.getElementById(id).getContext("2d"), cfg);
  };

  makeChart("genres", "genresChart", {
    type: "bar",
    data: {
      labels: data.topGenres.map((g) => g.genre),
      datasets: [{ label: "Titles", data: data.topGenres.map((g) => g.count), backgroundColor: "#e50914", borderRadius: 5 }],
    },
    options: { indexAxis: "y", responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } } },
  });

  makeChart("years", "yearTrendChart", {
    type: "line",
    data: {
      labels: data.yearTrend.map((y) => y.year),
      datasets: [
        { label: "Movies", data: data.yearTrend.map((y) => y.movies), borderColor: "#e50914", tension: 0.3 },
        { label: "TV Shows", data: data.yearTrend.map((y) => y.shows), borderColor: "#46d369", tension: 0.3 },
      ],
    },
    options: { responsive: true, maintainAspectRatio: false },
  });

  makeChart("imdb", "imdbChart", {
    type: "bar",
    data: {
      labels: data.imdbDistribution.map((b) => b.bucket),
      datasets: [{ label: "Titles", data: data.imdbDistribution.map((b) => b.count), backgroundColor: "#f5c518", borderRadius: 5 }],
    },
    options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } } },
  });

  document.getElementById("clustersList").innerHTML = data.clusters
    .map(
      (c) => `
      <div class="cluster-item">
        <strong>${c.name} (${c.count})</strong>
        <span style="color:#f5c518;">Avg IMDb: ${c.avgImdb}</span><br/>
        <span style="color:#9ca3af;">${c.sampleTitles.join(", ")}</span>
      </div>`
    )
    .join("");
}

function switchTab(tabName) {
  document.querySelectorAll(".nav-tab").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabName));
  document.querySelectorAll(".tab-view").forEach((v) => v.classList.toggle("active", v.id === `tab-${tabName}`));
  if (tabName === "watchlist") loadWatchlistTab();
  if (tabName === "catalog") loadCatalogTab();
  if (tabName === "analytics") loadAnalyticsTab();
}

function bindEvents() {
  document.querySelectorAll(".nav-tab").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  document.getElementById("modalCloseBtn").addEventListener("click", () => {
    document.getElementById("detailModal").classList.add("hidden");
  });

  const titleInput = document.getElementById("titleInput");
  const suggestBox = document.getElementById("suggestDropdown");
  titleInput.addEventListener("input", async () => {
    const q = titleInput.value.trim();
    if (q.length < 2) {
      suggestBox.classList.remove("open");
      return;
    }
    const items = await api(`/api/titles/suggest?q=${encodeURIComponent(q)}`);
    if (!items.length) {
      suggestBox.classList.remove("open");
      return;
    }
    suggestBox.innerHTML = items
      .map((i) => `<div class="suggest-item" data-title="${i.title}"><span>${i.title}</span><span style="color:#9ca3af;">${i.type} • ${i.releaseYear}</span></div>`)
      .join("");
    suggestBox.classList.add("open");
    suggestBox.querySelectorAll(".suggest-item").forEach((el) => {
      el.addEventListener("click", () => {
        titleInput.value = el.dataset.title;
        suggestBox.classList.remove("open");
        runTitleRecommend(el.dataset.title);
      });
    });
  });

  document.getElementById("titleSearchForm").addEventListener("submit", (e) => {
    e.preventDefault();
    suggestBox.classList.remove("open");
    runTitleRecommend(titleInput.value);
  });

  document.querySelectorAll(".chip").forEach((c) => {
    c.addEventListener("click", () => {
      titleInput.value = c.dataset.title;
      runTitleRecommend(c.dataset.title);
    });
  });

  document.getElementById("sameTypeToggle").addEventListener("change", () => runTitleRecommend(titleInput.value));
  document.getElementById("qualityWeightSlider").addEventListener("input", (e) => {
    document.getElementById("qualityWeightLabel").textContent = `${e.target.value}%`;
  });
  document.getElementById("qualityWeightSlider").addEventListener("change", () => runTitleRecommend(titleInput.value));

  document.getElementById("moodForm").addEventListener("submit", (e) => {
    e.preventDefault();
    runMoodSearch(document.getElementById("moodInput").value);
  });
  document.querySelectorAll(".mood-chip").forEach((c) => {
    c.addEventListener("click", () => {
      document.getElementById("moodInput").value = c.dataset.query;
      runMoodSearch(c.dataset.query);
    });
  });

  document.getElementById("clearWatchlistBtn").addEventListener("click", () => {
    appState.likedIds = [];
    appState.likedTitles = {};
    saveLikes();
    loadWatchlistTab();
  });

  ["catalogSearch", "catalogType", "catalogGenre", "catalogMinImdb", "catalogSort"].forEach((id) => {
    document.getElementById(id).addEventListener(id === "catalogSearch" ? "input" : "change", loadCatalogTab);
  });
}

(async function init() {
  saveLikes();
  bindEvents();
  const h = await api("/api/health");
  document.getElementById("navMetricsPill").textContent = `${h.totalTitles.toLocaleString()} Titles • Hit@5 ${(h.metrics.genreHitAt5 * 100).toFixed(1)}%`;
  document.getElementById("titleInput").value = "Stranger Things";
  await runTitleRecommend("Stranger Things");
  document.getElementById("moodInput").value = "mind-bending sci-fi mystery with time travel";
  await runMoodSearch("mind-bending sci-fi mystery with time travel");
})();
