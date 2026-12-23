(() => {
  "use strict";

  const Icons = window.StudioIcons;

  const state = {
    categories: [],
    availableEmbeddingModels: [],
    stats: null,
    folders: [],
    locations: [],
    persons: [],
    facets: null,
    health: null,
    activeJob: null,

    // Navigation & multi-tag filter state
    navMode: "all", // all | live | heic | raw | untagged | trash | category | folder | person | location | unlocated
    selectedTags: [],
    multiTagMode: false,
    tagMatchMode: "all", // all (AND) | any (OR)
    activeFolderId: 0,
    activeLocationId: 0,
    selectedPersonIds: [],
    multiPersonMode: false,
    activeTripId: "",

    // Search & filter state
    searchQ: "",
    searchMode: "keyword", // keyword | semantic
    filterFormat: "",
    filterOrientation: "",
    filterAiStatus: "",
    filterMinFaces: 0,
    filterDateFrom: "",
    filterDateTo: "",
    sortBy: "taken_desc",

    // Loaded photo list for current query
    photos: [],
    photoMap: new Map(), // photo_id (string) -> photo object
    totalCount: 0,
    totalBytes: 0,

    // Multi-selection state (stores blake3 photo_id strings)
    selectedIds: new Set(),
    lastClickedIndex: -1,

    // Virtual Grid geometry
    targetTileSize: 200,
    gap: 10,
    virtualRows: [],
    rowOffsets: [],
    totalCanvasHeight: 0,
    tileLayoutMap: new Map(), // photoId -> { top, left, size, index }
    mountedRows: new Map(),   // rowIndex -> DOM element

    // Lightbox state
    lightboxOpen: false,
    lightboxIndex: -1,
    lightboxZoom: 1,
    inspectorOpen: true,

    // Folder browser state
    fsCurrentPath: "",
    fsParentPath: "",

    // Merge & Location modals
    mergeSelectedIds: [],
    mergeLocationIds: [],
    assignLocationTargetIds: [],
  };

  const $ = (sel) => document.querySelector(sel);
  const el = {
    categoryNavList: $("#category-nav-list"),
    tagHintBar: $("#tag-hint-bar"),
    btnToggleMultiTag: $("#btn-toggle-multi-tag"),
    btnToggleTagMatch: $("#btn-toggle-tag-match"),
    locationsGrid: $("#locations-grid"),
    btnUnlocatedPhotos: $("#btn-unlocated-photos"),
    btnMergeLocations: $("#btn-merge-locations"),
    personsGrid: $("#persons-grid"),
    personHintBar: $("#person-hint-bar"),
    foldersList: $("#folders-list"),
    storageSummary: $("#storage-summary"),
    btnModeKeyword: $("#btn-mode-keyword"),
    btnModeSemantic: $("#btn-mode-semantic"),
    searchInput: $("#search-input"),
    btnClearSearch: $("#btn-clear-search"),
    btnToggleFilters: $("#btn-toggle-filters"),
    activeFilterDot: $("#active-filter-dot"),
    advancedFilterPanel: $("#advanced-filter-panel"),
    gridSizeSlider: $("#grid-size-slider"),
    sortSelect: $("#sort-select"),
    modelDot: $("#model-dot"),
    modelStatusText: $("#model-status-text"),
    queueStatusText: $("#queue-status-text"),
    btnInstantRefuse: $("#btn-instant-refuse"),
    btnReanalyzeMenu: $("#btn-reanalyze-menu"),
    aiProgressTrack: $("#ai-progress-track"),
    aiProgressFill: $("#ai-progress-fill"),
    viewTitle: $("#current-view-title"),
    viewSubtitle: $("#current-view-subtitle"),
    activeChips: $("#active-chips"),
    btnSelectAll: $("#btn-select-all"),
    btnEmptyTrash: $("#btn-empty-trash"),
    viewport: $("#gallery-viewport"),
    canvas: $("#virtual-canvas"),
    marqueeBox: $("#marquee-box"),
    emptyState: $("#empty-state"),
    emptyTitle: $("#empty-title"),
    emptyDesc: $("#empty-desc"),
    emptyGuideSteps: $("#empty-guide-steps"),
    selectionDock: $("#selection-dock"),
    selectedCountBadge: $("#selected-count-badge"),
    selectedSizeText: $("#selected-size-text"),
    dockNormalActions: $("#dock-normal-actions"),
    dockTrashActions: $("#dock-trash-actions"),
    batchAddTagSelect: $("#batch-add-tag-select"),
    batchRejectTagSelect: $("#batch-reject-tag-select"),
    lightbox: $("#lightbox"),
    lbFilename: $("#lb-filename"),
    lbFormatBadge: $("#lb-format-badge"),
    lbLiveBtn: $("#lb-live-btn"),
    lbImage: $("#lb-image"),
    lbLiveVideo: $("#lb-live-video"),
    lbMediaWrap: $("#lb-media-wrap"),
    lbZoomText: $("#lb-zoom-text"),
    lbTags: $("#lb-tags"),
    lbAddTagSelect: $("#lb-add-tag-select"),
    lbRejectedBlock: $("#lb-rejected-block"),
    lbRejectedTags: $("#lb-rejected-tags"),
    lbEvidence: $("#lb-evidence"),
    lbLocationBox: $("#lb-location-box"),
    lbPersons: $("#lb-persons"),
    lbExifSummary: $("#lb-exif-summary"),
    lbExifList: $("#lb-exif-list"),
    lbInspector: $("#lightbox-inspector"),
    folderModal: $("#folder-modal"),
    folderPathInput: $("#folder-path-input"),
    fsShortcuts: $("#fs-shortcuts"),
    fsCurrentPath: $("#fs-current-path"),
    fsImgHint: $("#fs-img-hint"),
    fsDirList: $("#fs-dir-list"),
    reanalyzeModal: $("#reanalyze-modal"),
    reindexModelSelect: $("#reindex-model-select"),
    mergeModal: $("#merge-modal"),
    mergePersonsGrid: $("#merge-persons-grid"),
    mergeLocationModal: $("#merge-location-modal"),
    mergeLocationsGrid: $("#merge-locations-grid"),
    assignLocationModal: $("#assign-location-modal"),
    assignLocationTitle: $("#assign-location-title"),
    assignLocationDesc: $("#assign-location-desc"),
    assignLocationInput: $("#assign-location-input"),
    existingLocationsPicksWrap: $("#existing-locations-picks-wrap"),
    existingLocationsPicks: $("#existing-locations-picks"),
    toastContainer: $("#toast-container"),
  };

  let jobPollTimer = null;

  function toast(msg, duration = 2800) {
    const div = document.createElement("div");
    div.className = "toast";
    div.textContent = msg;
    el.toastContainer.appendChild(div);
    setTimeout(() => div.remove(), duration);
  }

  function formatBytes(bytes) {
    if (!bytes || bytes <= 0) return "0 B";
    const units = ["B", "KB", "MB", "GB", "TB"];
    let i = 0;
    let val = bytes;
    while (val >= 1024 && i < units.length - 1) {
      val /= 1024;
      i++;
    }
    return `${val.toFixed(i === 0 ? 0 : 1)} ${units[i]}`;
  }

  async function api(url, opts = {}) {
    const options = { ...opts };
    if (options.body && typeof options.body === "object") {
      options.headers = { "Content-Type": "application/json", ...(options.headers || {}) };
      options.body = JSON.stringify(options.body);
    }
    const resp = await fetch(url, options);
    const data = await resp.json().catch(() => ({ ok: false, detail: `HTTP ${resp.status}` }));
    if (!resp.ok || data.ok === false) {
      throw new Error(data.detail || data.error || `请求失败 (${resp.status})`);
    }
    return data;
  }

  // ==================== 初始化 ====================
  async function init() {
    Icons.hydrate();
    bindEvents();
    await refreshBootstrap();
    await loadPhotos();
    connectSSE();
  }

  function populateDynamicSelects() {
    const optsHtml = state.categories
      .map((name) => `<option value="${escapeHtml(name)}">${escapeHtml(Icons.catLabel(name))}</option>`)
      .join("");

    el.batchAddTagSelect.innerHTML = `<option value="">+ 添加标签…</option>` + optsHtml;
    el.batchRejectTagSelect.innerHTML = `<option value="">排除误标…</option>` + optsHtml;
    el.lbAddTagSelect.innerHTML = `<option value="">+ 添加标签…</option>` + optsHtml;

    const activeEmb = state.health?.models_runtime?.active_models?.embedding || "";
    if (state.availableEmbeddingModels.length) {
      el.reindexModelSelect.innerHTML = state.availableEmbeddingModels
        .map(
          (mid) =>
            `<option value="${escapeHtml(mid)}" ${mid === activeEmb ? "selected" : ""}>${escapeHtml(mid)}${
              mid === activeEmb ? " (当前)" : ""
            }</option>`
        )
        .join("");
    }
  }

  async function refreshBootstrap() {
    try {
      const data = await api("/api/v1/studio/bootstrap");
      state.categories = data.categories || [];
      state.availableEmbeddingModels = data.available_embedding_models || [];
      state.stats = data.stats;
      state.folders = data.folders || [];
      state.locations = data.locations || [];
      state.persons = data.persons || [];
      state.facets = data.facets;
      state.health = data.health;
      state.activeJob = data.latest_job;
      populateDynamicSelects();
      renderSidebar();
      renderFacets();
      renderEngineAndJobStatus();
      ensureJobPollingIfRunning();
    } catch (err) {
      toast(`初始化失败: ${err.message}`);
    }
  }

  function ensureJobPollingIfRunning() {
    if (state.activeJob && state.activeJob.status === "running") {
      if (!jobPollTimer) {
        const jid = state.activeJob.job_id;
        jobPollTimer = setInterval(async () => {
          try {
            const job = await api(`/api/v1/jobs/${jid}`);
            state.activeJob = job;
            renderEngineAndJobStatus();
            if (job.status !== "running") {
              clearInterval(jobPollTimer);
              jobPollTimer = null;
              await refreshBootstrap();
              await loadPhotos(false);
            }
          } catch (_) {
            clearInterval(jobPollTimer);
            jobPollTimer = null;
          }
        }, 1200);
      }
    } else if (jobPollTimer) {
      clearInterval(jobPollTimer);
      jobPollTimer = null;
    }
  }

  // ==================== 左侧导航渲染 ====================
  function renderSidebar() {
    const st = state.stats || {
      total_photos: 0,
      total_bytes: 0,
      live_count: 0,
      heic_count: 0,
      raw_count: 0,
      untagged_count: 0,
      unlocated_count: 0,
      trashed_count: 0,
      categories: {},
    };

    $("#count-all").textContent = st.total_photos;
    $("#count-live").textContent = st.live_count;
    $("#count-heic").textContent = st.heic_count;
    $("#count-raw").textContent = st.raw_count;
    $("#count-untagged").textContent = st.untagged_count || 0;
    $("#count-trash").textContent = st.trashed_count;
    el.storageSummary.textContent = formatBytes(st.total_bytes);

    document.querySelectorAll(".nav-section > .nav-item").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.nav === state.navMode);
    });

    // 多标签模式提示
    el.btnToggleMultiTag.classList.toggle("active", state.multiTagMode);
    el.btnToggleTagMatch.classList.toggle("hidden", !state.multiTagMode);
    el.btnToggleTagMatch.textContent = state.tagMatchMode === "all" ? "交集" : "并集";
    el.btnToggleTagMatch.classList.toggle("active", state.tagMatchMode === "all");

    if (state.multiTagMode) {
      el.tagHintBar.classList.remove("hidden");
      el.tagHintBar.textContent =
        state.selectedTags.length > 0
          ? `已选 ${state.selectedTags.length} 项 · ${state.tagMatchMode === "all" ? "同时满足" : "满足任一"}`
          : "依次点选多个分类组合筛选";
    } else {
      el.tagHintBar.classList.add("hidden");
    }

    // 智能分类列表 (现代矢量图标 + 精简短标签)
    el.categoryNavList.innerHTML = state.categories
      .map((name) => {
        const cnt = (st.categories && st.categories[name]) || 0;
        const isAct = state.navMode === "category" && state.selectedTags.includes(name);
        const tone = Icons.catTone(name);
        return `
          <button class="nav-item ${isAct ? "active" : ""}" data-cat="${escapeHtml(name)}">
            <span class="nav-icon tone-${tone}">${Icons.catSvg(name, 15)}</span>
            <span class="nav-label">${escapeHtml(Icons.catLabel(name))}</span>
            <span class="nav-badge">${cnt}</span>
          </button>
        `;
      })
      .join("");

    el.categoryNavList.querySelectorAll(".nav-item").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        const cat = btn.dataset.cat;
        state.navMode = "category";
        state.activeFolderId = 0;
        state.activeLocationId = 0;
        state.selectedPersonIds = [];
        state.activeTripId = "";

        if (state.multiTagMode || e.ctrlKey || e.metaKey) {
          const idx = state.selectedTags.indexOf(cat);
          if (idx >= 0) state.selectedTags.splice(idx, 1);
          else state.selectedTags.push(cat);
          if (state.selectedTags.length === 0) state.navMode = "all";
        } else {
          state.selectedTags = [cat];
        }
        clearSelection();
        renderSidebar();
        renderFacets();
        loadPhotos();
      });
    });

    // 拍摄地点卡片
    const unlocatedCnt = st.unlocated_count || 0;
    el.btnUnlocatedPhotos.classList.toggle("active", state.navMode === "unlocated");
    el.btnUnlocatedPhotos.textContent = unlocatedCnt > 0 ? `未记录 ${unlocatedCnt}` : "未记录";

    if (!state.locations.length) {
      el.locationsGrid.innerHTML = `<div class="empty-mini">尚无地点记录</div>`;
    } else {
      el.locationsGrid.innerHTML = state.locations
        .map((loc) => {
          const active = state.navMode === "location" && state.activeLocationId === loc.id;
          const coverSrc = loc.cover_photo_id
            ? `/api/v1/photos/${encodeURIComponent(loc.cover_photo_id)}/thumbnail`
            : "";
          const iconSvg = Icons.svg(loc.is_home ? "home" : "mapPin", 13);
          const subParts = [];
          if (loc.is_home) subParts.push("常驻地");
          if (loc.region && loc.region !== loc.name) subParts.push(loc.region);
          const subText = subParts.join(" · ") || "地点相册";
          return `
            <div class="location-card ${active ? "active" : ""}" data-lid="${loc.id}">
              <div class="location-thumb">
                ${coverSrc ? `<img src="${coverSrc}" loading="lazy" alt="${escapeHtml(loc.name)}" />` : iconSvg}
              </div>
              <div class="location-info">
                <div class="location-title" title="${escapeHtml(loc.name)}">
                  ${iconSvg}
                  <span>${escapeHtml(loc.name)}</span>
                </div>
                <div class="location-sub">${escapeHtml(subText)}</div>
              </div>
              <div class="location-right">
                <button class="location-edit-btn" data-loc-rename="${loc.id}" data-loc-name="${escapeHtml(loc.name)}" title="重命名">
                  ${Icons.svg("edit", 11)}
                </button>
                <span class="location-count">${loc.photo_count}</span>
              </div>
            </div>
          `;
        })
        .join("");

      el.locationsGrid.querySelectorAll(".location-card").forEach((card) => {
        card.addEventListener("click", (e) => {
          if (e.target.closest(".location-edit-btn")) return;
          state.navMode = "location";
          state.activeLocationId = Number(card.dataset.lid);
          state.selectedTags = [];
          state.activeFolderId = 0;
          state.selectedPersonIds = [];
          clearSelection();
          renderSidebar();
          loadPhotos();
        });
      });

      el.locationsGrid.querySelectorAll(".location-edit-btn").forEach((btn) => {
        btn.addEventListener("click", async (e) => {
          e.stopPropagation();
          const lid = Number(btn.dataset.locRename);
          const oldName = btn.dataset.locName;
          const newName = window.prompt("重命名地点相册：", oldName);
          if (newName && newName.trim() && newName.trim() !== oldName) {
            try {
              await api(`/api/v1/studio/locations/${lid}/rename`, {
                method: "POST",
                body: { name: newName.trim() },
              });
              toast(`已重命名为「${newName.trim()}」`);
              await refreshBootstrap();
              await loadPhotos(false);
            } catch (err) {
              toast(err.message);
            }
          }
        });
      });
    }

    // 人物头像墙
    $("#btn-toggle-multi-person").classList.toggle("active", state.multiPersonMode);
    if (state.multiPersonMode) {
      el.personHintBar.classList.remove("hidden");
      el.personHintBar.textContent =
        state.selectedPersonIds.length > 0
          ? `已选 ${state.selectedPersonIds.length} 人同框`
          : "点选多个头像筛选同框合照";
    } else {
      el.personHintBar.classList.add("hidden");
    }

    if (!state.persons.length) {
      el.personsGrid.innerHTML = `<div class="empty-mini">尚无人物聚类</div>`;
    } else {
      el.personsGrid.innerHTML = state.persons
        .map((p) => {
          const active = state.selectedPersonIds.includes(p.id);
          const avSrc = p.avatar_face_id ? `/api/v1/faces/${p.avatar_face_id}/avatar` : "";
          return `
            <div class="person-card ${active ? "active" : ""}" data-pid="${p.id}">
              <button class="person-edit-btn" data-rename="${p.id}" data-name="${escapeHtml(p.name)}" title="重命名">
                ${Icons.svg("edit", 10)}
              </button>
              <div class="person-avatar-wrap">
                ${avSrc ? `<img src="${avSrc}" loading="lazy" alt="${escapeHtml(p.name)}" />` : ""}
              </div>
              <div class="person-name" title="${escapeHtml(p.name)}">${escapeHtml(p.name)}</div>
              <div class="person-count">${p.photo_count} 张</div>
            </div>
          `;
        })
        .join("");

      el.personsGrid.querySelectorAll(".person-card").forEach((card) => {
        card.addEventListener("click", (e) => {
          if (e.target.closest(".person-edit-btn")) return;
          const pid = Number(card.dataset.pid);
          state.navMode = "person";
          state.selectedTags = [];
          state.activeFolderId = 0;
          state.activeLocationId = 0;

          if (state.multiPersonMode || e.ctrlKey || e.metaKey) {
            const idx = state.selectedPersonIds.indexOf(pid);
            if (idx >= 0) state.selectedPersonIds.splice(idx, 1);
            else state.selectedPersonIds.push(pid);
            if (state.selectedPersonIds.length === 0) state.navMode = "all";
          } else {
            state.selectedPersonIds = [pid];
          }
          clearSelection();
          renderSidebar();
          loadPhotos();
        });
      });

      el.personsGrid.querySelectorAll(".person-edit-btn").forEach((btn) => {
        btn.addEventListener("click", async (e) => {
          e.stopPropagation();
          const pid = Number(btn.dataset.rename);
          const oldName = btn.dataset.name;
          const newName = window.prompt("重命名人物：", oldName);
          if (newName && newName.trim() && newName.trim() !== oldName) {
            try {
              await api(`/api/v1/studio/persons/${pid}/rename`, {
                method: "POST",
                body: { name: newName.trim() },
              });
              toast(`已重命名为「${newName.trim()}」`);
              await refreshBootstrap();
              await loadPhotos(false);
            } catch (err) {
              toast(err.message);
            }
          }
        });
      });
    }

    // 存储源目录
    if (!state.folders.length) {
      el.foldersList.innerHTML = `<div class="empty-mini">点击「+ 导入」添加目录</div>`;
    } else {
      el.foldersList.innerHTML = state.folders
        .map((f) => {
          const active = state.navMode === "folder" && state.activeFolderId === f.id;
          return `
            <div class="folder-row ${active ? "active" : ""}" data-fid="${f.id}">
              <span class="folder-icon-wrap">${Icons.svg("folder", 15)}</span>
              <div class="folder-meta">
                <div class="folder-name" title="${escapeHtml(f.path)}">${escapeHtml(f.name)}</div>
                <div class="folder-sub">${f.analyzed_count}/${f.photo_count} 张 · ${escapeHtml(f.path)}</div>
              </div>
              <div class="folder-actions">
                <button class="mini-icon-btn" data-scan="${f.id}" title="增量扫描">${Icons.svg("refresh", 12)}</button>
                <button class="mini-icon-btn" data-rm="${f.id}" title="移除目录记录">${Icons.svg("close", 12)}</button>
              </div>
            </div>
          `;
        })
        .join("");

      el.foldersList.querySelectorAll(".folder-row").forEach((row) => {
        row.addEventListener("click", (e) => {
          if (e.target.closest(".mini-icon-btn")) return;
          state.navMode = "folder";
          state.activeFolderId = Number(row.dataset.fid);
          state.activeLocationId = 0;
          state.selectedTags = [];
          state.selectedPersonIds = [];
          clearSelection();
          renderSidebar();
          loadPhotos();
        });
      });

      el.foldersList.querySelectorAll("[data-scan]").forEach((btn) => {
        btn.addEventListener("click", async (e) => {
          e.stopPropagation();
          const fid = Number(btn.dataset.scan);
          toast("已启动增量扫描…");
          try {
            await api(`/api/v1/studio/folders/${fid}/scan`, { method: "POST" });
            await refreshBootstrap();
          } catch (err) {
            toast(err.message);
          }
        });
      });

      el.foldersList.querySelectorAll("[data-rm]").forEach((btn) => {
        btn.addEventListener("click", async (e) => {
          e.stopPropagation();
          const fid = Number(btn.dataset.rm);
          if (!window.confirm("从图库移除此目录记录？（不会删除磁盘原文件）")) return;
          try {
            await api(`/api/v1/studio/folders/${fid}`, { method: "DELETE" });
            if (state.activeFolderId === fid) {
              state.navMode = "all";
              state.activeFolderId = 0;
            }
            await refreshBootstrap();
            await loadPhotos();
          } catch (err) {
            toast(err.message);
          }
        });
      });
    }
  }

  // ==================== 分层筛选胶囊渲染 ====================
  function renderFacets() {
    const fc = state.facets;
    if (!fc) return;

    const tripsContainer = $("#facet-trips");
    if (!fc.trips || !fc.trips.length) {
      tripsContainer.innerHTML = `<span class="empty-mini">导入含 GPS 照片后自动聚合行程</span>`;
    } else {
      tripsContainer.innerHTML = fc.trips
        .map((tr) => {
          const act = state.activeTripId === tr.trip_id;
          const dateSpan = `${(tr.start_at || "").slice(0, 10)} ~ ${(tr.end_at || "").slice(5, 10)}`;
          const dist = tr.dist_from_home_km ? ` · ${Math.round(tr.dist_from_home_km)}km` : "";
          return `<button class="facet-pill ${act ? "active" : ""}" data-trip="${escapeHtml(tr.trip_id)}">${Icons.svg("plane", 12)} <span>${escapeHtml(dateSpan)}${escapeHtml(dist)} (${tr.photo_count})</span></button>`;
        })
        .join("");
      tripsContainer.querySelectorAll(".facet-pill").forEach((b) => {
        b.addEventListener("click", () => {
          state.activeTripId = state.activeTripId === b.dataset.trip ? "" : b.dataset.trip;
          renderFacets();
          loadPhotos();
        });
      });
    }

    const camContainer = $("#facet-cameras");
    if (!fc.cameras || !fc.cameras.length) {
      camContainer.innerHTML = `<span class="empty-mini">暂无设备记录</span>`;
    } else {
      camContainer.innerHTML = fc.cameras
        .map((c) => {
          const act = state.searchMode === "keyword" && state.searchQ.toLowerCase().includes(c.model.toLowerCase());
          return `<button class="facet-pill ${act ? "active" : ""}" data-kw="${escapeHtml(c.model)}">${Icons.svg("camera", 12)} <span>${escapeHtml(c.model)} (${c.count})</span></button>`;
        })
        .join("");
      camContainer.querySelectorAll(".facet-pill").forEach((b) => {
        b.addEventListener("click", () => {
          setSearchMode("keyword", false);
          toggleSearchKeyword(b.dataset.kw);
        });
      });
    }

    const tagContainer = $("#facet-tags");
    if (!fc.top_tags || !fc.top_tags.length) {
      tagContainer.innerHTML = `<span class="empty-mini">暂无标签数据</span>`;
    } else {
      tagContainer.innerHTML = fc.top_tags
        .map((t) => {
          const act = state.navMode === "category" && state.selectedTags.includes(t.tag);
          return `<button class="facet-pill ${act ? "active" : ""}" data-tag="${escapeHtml(t.tag)}">${Icons.catSvg(t.tag, 12)} <span>${escapeHtml(Icons.catLabel(t.tag))} (${t.count})</span></button>`;
        })
        .join("");
      tagContainer.querySelectorAll(".facet-pill").forEach((b) => {
        b.addEventListener("click", () => {
          const tg = b.dataset.tag;
          state.navMode = "category";
          const idx = state.selectedTags.indexOf(tg);
          if (idx >= 0) state.selectedTags.splice(idx, 1);
          else state.selectedTags.push(tg);
          if (state.selectedTags.length > 1) state.multiTagMode = true;
          if (state.selectedTags.length === 0) state.navMode = "all";
          renderSidebar();
          renderFacets();
          loadPhotos();
        });
      });
    }
  }

  function toggleSearchKeyword(kw) {
    const parts = state.searchQ.split(/\s+/).filter(Boolean);
    const idx = parts.findIndex((p) => p.toLowerCase() === kw.toLowerCase());
    if (idx >= 0) parts.splice(idx, 1);
    else parts.push(kw);
    state.searchQ = parts.join(" ");
    el.searchInput.value = state.searchQ;
    el.btnClearSearch.classList.toggle("hidden", !state.searchQ);
    renderFacets();
    loadPhotos();
  }

  function setSearchMode(mode, reload = true) {
    state.searchMode = mode;
    el.btnModeKeyword.classList.toggle("active", mode === "keyword");
    el.btnModeSemantic.classList.toggle("active", mode === "semantic");
    el.searchInput.placeholder =
      mode === "semantic"
        ? "描述画面搜图，如 sunset lake、a tabby cat、发票…"
        : "搜索地点、人物、标签、设备或日期…";
    if (reload && state.searchQ.trim()) {
      loadPhotos();
    }
  }

  function renderEngineAndJobStatus() {
    const rt = state.health?.models_runtime || {};
    const mem = state.health?.unified_memory || {};
    const activeEmb = rt.active_models?.embedding || "siglip2_base_fp16";
    const memShort =
      mem.MemAvailable && mem.MemTotal ? `${mem.MemAvailable} / ${mem.MemTotal} GiB` : "就绪";

    const metricModelEl = $("#metric-active-model");
    const metricMemEl = $("#metric-memory");
    if (metricModelEl) metricModelEl.textContent = activeEmb;
    if (metricMemEl) metricMemEl.textContent = memShort;

    const job = state.activeJob;
    if (job && job.status === "running") {
      el.modelDot.className = "status-dot loading";
      const tot = job.total_items || 0;
      const cur = job.processed_items || 0;
      el.modelStatusText.textContent = tot > 0 ? `处理中 ${cur}/${tot}` : "扫描中…";
      el.queueStatusText.textContent = activeEmb;
      el.aiProgressTrack.classList.remove("hidden");
      const pct = tot > 0 ? Math.min(100, Math.round((cur / tot) * 100)) : 20;
      el.aiProgressFill.style.width = `${Math.max(6, pct)}%`;
    } else {
      el.modelDot.className = "status-dot ready";
      el.modelStatusText.textContent = "GPU 就绪";
      const totalIndexed = state.stats?.indexed_count || 0;
      el.queueStatusText.textContent =
        totalIndexed > 0
          ? `${totalIndexed} 张 · 余量 ${mem.MemAvailable || "—"}G`
          : `余量 ${mem.MemAvailable || "—"}G`;
      el.aiProgressTrack.classList.add("hidden");
    }
  }

  // ==================== 照片检索与头部状态 ====================
  async function loadPhotos(resetScroll = true) {
    const params = new URLSearchParams();
    params.set("sort_by", state.sortBy);
    params.set("limit", "20000");

    if (state.navMode === "trash") {
      params.set("trashed", "true");
    } else {
      params.set("trashed", "false");
      if (state.navMode === "live") params.set("format_group", "live");
      else if (state.navMode === "heic") params.set("format_group", "heic");
      else if (state.navMode === "raw") params.set("format_group", "raw");
      else if (state.navMode === "untagged") params.set("untagged", "true");
      else if (state.navMode === "category" && state.selectedTags.length > 0) {
        params.set("tags", state.selectedTags.join(","));
        params.set("match", state.tagMatchMode);
      } else if (state.navMode === "folder" && state.activeFolderId > 0) {
        params.set("folder_id", String(state.activeFolderId));
      } else if (state.navMode === "location" && state.activeLocationId > 0) {
        params.set("location_id", String(state.activeLocationId));
      } else if (state.navMode === "unlocated") {
        params.set("unlocated", "true");
      } else if (state.navMode === "person" && state.selectedPersonIds.length > 0) {
        params.set("person_ids", state.selectedPersonIds.join(","));
      }
    }

    if (state.activeTripId) params.set("trip_id", state.activeTripId);
    if (state.searchQ.trim()) {
      params.set("q", state.searchQ.trim());
      params.set("search_mode", state.searchMode);
    }
    if (state.filterFormat) params.set("format_group", state.filterFormat);
    if (state.filterOrientation) params.set("orientation", state.filterOrientation);
    if (state.filterAiStatus) params.set("ai_status", state.filterAiStatus);
    if (state.filterMinFaces > 0) params.set("min_faces", String(state.filterMinFaces));
    if (state.filterDateFrom) params.set("date_from", state.filterDateFrom);
    if (state.filterDateTo) params.set("date_to", state.filterDateTo);

    try {
      const data = await api(`/api/v1/studio/photos?${params.toString()}`);
      state.photos = data.items || [];
      state.totalCount = data.total || 0;
      state.totalBytes = data.total_bytes || 0;
      state.photoMap.clear();
      state.photos.forEach((p, idx) => {
        p._index = idx;
        state.photoMap.set(p.id, p);
      });

      for (const sid of Array.from(state.selectedIds)) {
        if (!state.photoMap.has(sid)) state.selectedIds.delete(sid);
      }

      updateViewHeader();
      updateSelectionDock();
      rebuildVirtualLayout();
      if (resetScroll) el.viewport.scrollTop = 0;
      renderVisibleVirtualRows(true);

      // Refract ambient color from the top visible photo through the 3D frosted glass panels
      const ambientEl = $("#ambient-photo-glow");
      if (ambientEl) {
        if (state.photos.length > 0 && state.photos[0].thumbnail_url) {
          ambientEl.style.backgroundImage = `url("${state.photos[0].thumbnail_url}")`;
          ambientEl.classList.add("active");
        } else {
          ambientEl.classList.remove("active");
        }
      }
    } catch (err) {
      toast(`查询失败: ${err.message}`);
    }
  }

  function updateViewHeader() {
    let title = "全部照片";
    if (state.navMode === "live") title = "实况照片";
    else if (state.navMode === "heic") title = "HEIC 照片";
    else if (state.navMode === "raw") title = "RAW 照片";
    else if (state.navMode === "untagged") title = "未分类照片";
    else if (state.navMode === "trash") title = "回收站";
    else if (state.navMode === "category") {
      const joiner = state.tagMatchMode === "all" ? " · " : " / ";
      title = state.selectedTags.map((t) => Icons.catLabel(t)).join(joiner) || "分类";
    } else if (state.navMode === "folder") {
      const f = state.folders.find((x) => x.id === state.activeFolderId);
      title = f ? f.name : "目录";
    } else if (state.navMode === "location") {
      const loc = state.locations.find((x) => x.id === state.activeLocationId);
      if (loc) {
        const reg = loc.region && loc.region !== loc.name ? ` · ${loc.region}` : "";
        title = `${loc.name}${reg}`;
      } else {
        title = "拍摄地点";
      }
    } else if (state.navMode === "unlocated") {
      title = "未记录地点";
    } else if (state.navMode === "person") {
      const names = state.selectedPersonIds.map(
        (id) => state.persons.find((p) => p.id === id)?.name || `人物 ${id}`
      );
      title = names.length > 1 ? `${names.join(" + ")} 同框` : names[0] || "人物";
    }

    el.viewTitle.textContent = title;
    el.viewSubtitle.textContent = `${state.totalCount} 张 · ${formatBytes(state.totalBytes)}`;
    el.btnEmptyTrash.classList.toggle("hidden", state.navMode !== "trash" || state.totalCount === 0);

    const chips = [];
    if (state.searchQ) {
      const prefix = state.searchMode === "semantic" ? "语义" : "搜索";
      chips.push({
        label: `${prefix}: ${state.searchQ}`,
        clear: () => {
          state.searchQ = "";
          el.searchInput.value = "";
          el.btnClearSearch.classList.add("hidden");
        },
      });
    }
    if (state.activeTripId) {
      chips.push({
        label: `行程 ${state.activeTripId.slice(-6)}`,
        clear: () => {
          state.activeTripId = "";
        },
      });
    }
    if (state.filterFormat) {
      chips.push({
        label: state.filterFormat.toUpperCase(),
        clear: () => {
          state.filterFormat = "";
          $("#filter-format").value = "";
        },
      });
    }
    if (state.filterOrientation) {
      const mapOri = { landscape: "横构图", portrait: "竖构图", square: "方构图" };
      chips.push({
        label: mapOri[state.filterOrientation] || state.filterOrientation,
        clear: () => {
          state.filterOrientation = "";
          $("#filter-orientation").value = "";
        },
      });
    }
    if (state.filterAiStatus) {
      chips.push({
        label: state.filterAiStatus === "done" ? "已索引" : "处理中",
        clear: () => {
          state.filterAiStatus = "";
          $("#filter-ai-status").value = "";
        },
      });
    }
    if (state.filterMinFaces > 0) {
      chips.push({
        label: `≥ ${state.filterMinFaces} 人`,
        clear: () => {
          state.filterMinFaces = 0;
          $("#filter-min-faces").value = "0";
        },
      });
    }
    if (state.filterDateFrom || state.filterDateTo) {
      chips.push({
        label: `${state.filterDateFrom || "…"} ~ ${state.filterDateTo || "…"}`,
        clear: () => {
          state.filterDateFrom = "";
          state.filterDateTo = "";
          $("#filter-date-from").value = "";
          $("#filter-date-to").value = "";
        },
      });
    }

    const hasAdvFilter = Boolean(
      state.activeTripId ||
        state.filterFormat ||
        state.filterOrientation ||
        state.filterAiStatus ||
        state.filterMinFaces > 0 ||
        state.filterDateFrom ||
        state.filterDateTo
    );
    el.activeFilterDot.classList.toggle("hidden", !hasAdvFilter);

    el.activeChips.innerHTML = "";
    chips.forEach((ch) => {
      const span = document.createElement("span");
      span.className = "filter-chip";
      span.innerHTML = `<span>${escapeHtml(ch.label)}</span>${Icons.svg("close", 11)}`;
      span.addEventListener("click", () => {
        ch.clear();
        renderFacets();
        loadPhotos();
      });
      el.activeChips.appendChild(span);
    });

    if (state.photos.length === 0) {
      el.emptyState.classList.remove("hidden");
      if (state.folders.length === 0 && (state.stats?.total_photos || 0) === 0) {
        el.emptyTitle.textContent = "导入照片目录";
        el.emptyDesc.textContent = "只读扫描本地或 NAS 目录，自动完成分类、地点、人物与实况配对。";
        el.emptyGuideSteps?.classList.remove("hidden");
        $("#btn-empty-add-folder").classList.remove("hidden");
      } else {
        el.emptyTitle.textContent = state.navMode === "trash" ? "回收站为空" : "无匹配照片";
        el.emptyDesc.textContent = state.navMode === "trash" ? "移入回收站的照片会在此显示。" : "可尝试切换分类或重置筛选条件。";
        el.emptyGuideSteps?.classList.add("hidden");
        $("#btn-empty-add-folder").classList.add("hidden");
      }
    } else {
      el.emptyState.classList.add("hidden");
    }
  }

  // ==================== 60fps 虚拟滚动照片网格引擎 ====================
  function rebuildVirtualLayout() {
    for (const dom of state.mountedRows.values()) {
      dom.remove();
    }
    state.mountedRows.clear();
    state.virtualRows = [];
    state.rowOffsets = [];
    state.tileLayoutMap.clear();

    if (!state.photos.length) {
      state.totalCanvasHeight = 0;
      el.canvas.style.height = "0px";
      return;
    }

    const availWidth = Math.max(320, el.viewport.clientWidth - 40);
    const gap = state.gap;
    const cols = Math.max(2, Math.floor((availWidth + gap) / (state.targetTileSize + gap)));
    const tileSize = Math.floor((availWidth - gap * (cols - 1)) / cols);

    const isSemanticActive = Boolean(state.searchMode === "semantic" && state.searchQ.trim());
    const groupByDate = !isSemanticActive && (state.sortBy === "taken_desc" || state.sortBy === "taken_asc");
    let y = 10;

    if (groupByDate) {
      let currentDate = null;
      let currentBucket = [];
      const groups = [];

      for (const p of state.photos) {
        const d = p.taken_date || "未知日期";
        if (d !== currentDate) {
          if (currentBucket.length) groups.push({ date: currentDate, items: currentBucket });
          currentDate = d;
          currentBucket = [p];
        } else {
          currentBucket.push(p);
        }
      }
      if (currentBucket.length) groups.push({ date: currentDate, items: currentBucket });

      for (const g of groups) {
        state.rowOffsets.push(y);
        state.virtualRows.push({
          type: "header",
          top: y,
          height: 42,
          date: g.date,
          photoIds: g.items.map((x) => x.id),
        });
        y += 42;

        for (let i = 0; i < g.items.length; i += cols) {
          const slice = g.items.slice(i, i + cols);
          state.rowOffsets.push(y);
          const tiles = slice.map((photo, cIdx) => {
            const left = cIdx * (tileSize + gap);
            const rect = { top: y, left, size: tileSize, index: photo._index };
            state.tileLayoutMap.set(photo.id, rect);
            return { photo, left, size: tileSize };
          });
          state.virtualRows.push({
            type: "tiles",
            top: y,
            height: tileSize + gap,
            tiles,
          });
          y += tileSize + gap;
        }
      }
    } else {
      for (let i = 0; i < state.photos.length; i += cols) {
        const slice = state.photos.slice(i, i + cols);
        state.rowOffsets.push(y);
        const tiles = slice.map((photo, cIdx) => {
          const left = cIdx * (tileSize + gap);
          const rect = { top: y, left, size: tileSize, index: photo._index };
          state.tileLayoutMap.set(photo.id, rect);
          return { photo, left, size: tileSize };
        });
        state.virtualRows.push({
          type: "tiles",
          top: y,
          height: tileSize + gap,
          tiles,
        });
        y += tileSize + gap;
      }
    }

    state.totalCanvasHeight = y + 20;
    el.canvas.style.height = `${state.totalCanvasHeight}px`;
  }

  function renderVisibleVirtualRows(forceRefresh = false) {
    const rows = state.virtualRows;
    if (!rows.length) return;

    const scrollTop = el.viewport.scrollTop;
    const viewH = el.viewport.clientHeight || 800;
    const overscan = 550;
    const minY = Math.max(0, scrollTop - overscan);
    const maxY = scrollTop + viewH + overscan;

    let lo = 0;
    let hi = rows.length - 1;
    let startIdx = 0;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      if (rows[mid].top + rows[mid].height < minY) {
        lo = mid + 1;
      } else {
        startIdx = mid;
        hi = mid - 1;
      }
    }

    let endIdx = startIdx;
    while (endIdx < rows.length && rows[endIdx].top <= maxY) {
      endIdx++;
    }

    for (const [rIdx, dom] of state.mountedRows.entries()) {
      if (forceRefresh || rIdx < startIdx || rIdx >= endIdx) {
        dom.remove();
        state.mountedRows.delete(rIdx);
      }
    }

    const frag = document.createDocumentFragment();
    for (let rIdx = startIdx; rIdx < endIdx; rIdx++) {
      if (state.mountedRows.has(rIdx)) continue;
      const row = rows[rIdx];
      const dom = row.type === "header" ? createDateHeaderDom(row) : createTilesRowDom(row);
      state.mountedRows.set(rIdx, dom);
      frag.appendChild(dom);
    }
    el.canvas.appendChild(frag);
  }

  function createDateHeaderDom(row) {
    const div = document.createElement("div");
    div.className = "v-date-row";
    div.style.top = `${row.top}px`;
    div.innerHTML = `
      <div class="date-title">
        <span>${escapeHtml(formatChineseDate(row.date))}</span>
        <span class="date-count">${row.photoIds.length} 张</span>
      </div>
      <button class="date-select-btn">选择当天</button>
    `;
    div.querySelector(".date-select-btn").addEventListener("click", () => {
      const allSelected = row.photoIds.every((id) => state.selectedIds.has(id));
      for (const id of row.photoIds) {
        if (allSelected) state.selectedIds.delete(id);
        else state.selectedIds.add(id);
      }
      syncMountedSelectionClasses();
      updateSelectionDock();
    });
    return div;
  }

  function formatTileTagsText(p) {
    if (p.ai_status !== "done") return "处理中…";
    if (!p.tag_names || !p.tag_names.length) return "未分类";
    const labels = p.tag_names.map((t) => Icons.catLabel(t));
    return labels.slice(0, 3).join(" · ") + (labels.length > 3 ? ` +${labels.length - 3}` : "");
  }

  function createTilesRowDom(row) {
    const wrapper = document.createElement("div");
    const checkSvg = Icons.svg("check", 13);

    for (const t of row.tiles) {
      const p = t.photo;
      const isSel = state.selectedIds.has(p.id);
      const tile = document.createElement("div");
      tile.className = "photo-tile" + (isSel ? " selected" : "");
      tile.dataset.id = String(p.id);
      tile.style.top = `${row.top}px`;
      tile.style.left = `${t.left}px`;
      tile.style.width = `${t.size}px`;
      tile.style.height = `${t.size}px`;

      const badges = [];
      if (p.similarity !== null && p.similarity !== undefined) {
        badges.push(`<span class="badge-pill badge-sim">${(p.similarity * 100).toFixed(0)}%</span>`);
      }
      if (p.location_name && state.navMode !== "location") {
        const locSvg = Icons.svg(p.location_is_home ? "home" : "mapPin", 10);
        badges.push(
          `<span class="badge-pill badge-loc" title="${escapeHtml(p.location_name)}">${locSvg}<span>${escapeHtml(p.location_name)}</span></span>`
        );
      }
      if (p.is_live) {
        badges.push(`<span class="badge-pill badge-live" title="悬停预览实况">${Icons.svg("live", 10)}<span>LIVE</span></span>`);
      }
      if (p.format_group === "raw") {
        badges.push(`<span class="badge-pill badge-raw">${escapeHtml(p.file_ext.toUpperCase())}</span>`);
      } else if (p.format_group === "heic") {
        badges.push(`<span class="badge-pill">HEIC</span>`);
      }

      const catText = formatTileTagsText(p);
      const faceBadge =
        p.face_count > 0 ? `<span class="tile-faces">${Icons.svg("user", 11)}<span>${p.face_count}</span></span>` : "";

      tile.innerHTML = `
        <div class="tile-check" data-check="${escapeHtml(p.id)}">${isSel ? checkSvg : ""}</div>
        <div class="tile-badges">${badges.join("")}</div>
        <img class="tile-img" src="${escapeHtml(p.thumbnail_url)}" loading="lazy" decoding="async" alt="${escapeHtml(p.file_name)}" />
        <div class="tile-footer">
          <span class="tile-cat" title="${escapeHtml((p.tag_names || []).join(", "))}">${escapeHtml(catText)}</span>
          ${faceBadge}
        </div>
      `;

      tile.querySelector(".tile-check").addEventListener("click", (e) => {
        e.stopPropagation();
        handlePhotoSelectClick(p, e.shiftKey);
      });

      tile.addEventListener("mouseenter", () => {
        const ambientEl = $("#ambient-photo-glow");
        if (ambientEl && p.thumbnail_url) {
          ambientEl.style.backgroundImage = `url("${p.thumbnail_url}")`;
          ambientEl.classList.add("active");
        }
      });

      tile.addEventListener("click", (e) => {
        if (state.selectedIds.size > 0 || e.shiftKey || e.ctrlKey || e.metaKey) {
          handlePhotoSelectClick(p, e.shiftKey);
        } else {
          openLightbox(p._index);
        }
      });

      // Apple Live Photo 悬停播放
      if (p.is_live && p.has_live_video && p.live_url) {
        let hoverVid = null;
        tile.addEventListener("mouseenter", () => {
          if (state.selectedIds.size > 0) return;
          hoverVid = document.createElement("video");
          hoverVid.className = "tile-live-video";
          hoverVid.src = p.live_url;
          hoverVid.muted = true;
          hoverVid.loop = true;
          hoverVid.playsInline = true;
          hoverVid.autoplay = true;
          tile.insertBefore(hoverVid, tile.querySelector(".tile-footer"));
          hoverVid.play().catch(() => {});
        });
        tile.addEventListener("mouseleave", () => {
          if (hoverVid) {
            hoverVid.pause();
            hoverVid.remove();
            hoverVid = null;
          }
        });
      }

      wrapper.appendChild(tile);
    }
    return wrapper;
  }

  // ==================== 多选与框选 ====================
  function handlePhotoSelectClick(photo, isShift) {
    const idx = photo._index;
    const willSelect = !state.selectedIds.has(photo.id);

    if (isShift && state.lastClickedIndex >= 0 && state.lastClickedIndex < state.photos.length) {
      const start = Math.min(state.lastClickedIndex, idx);
      const end = Math.max(state.lastClickedIndex, idx);
      for (let i = start; i <= end; i++) {
        const pid = state.photos[i].id;
        if (willSelect) state.selectedIds.add(pid);
        else state.selectedIds.delete(pid);
      }
    } else {
      if (willSelect) state.selectedIds.add(photo.id);
      else state.selectedIds.delete(photo.id);
    }

    state.lastClickedIndex = idx;
    syncMountedSelectionClasses();
    updateSelectionDock();
  }

  function syncMountedSelectionClasses() {
    const checkSvg = Icons.svg("check", 13);
    el.viewport.classList.toggle("selection-mode", state.selectedIds.size > 0);
    el.canvas.querySelectorAll(".photo-tile").forEach((tile) => {
      const pid = String(tile.dataset.id);
      const sel = state.selectedIds.has(pid);
      tile.classList.toggle("selected", sel);
      const chk = tile.querySelector(".tile-check");
      if (chk) chk.innerHTML = sel ? checkSvg : "";
    });
  }

  function clearSelection() {
    state.selectedIds.clear();
    state.lastClickedIndex = -1;
    syncMountedSelectionClasses();
    updateSelectionDock();
  }

  function updateSelectionDock() {
    const count = state.selectedIds.size;
    if (count === 0) {
      el.selectionDock.classList.add("hidden");
      el.btnSelectAll.textContent = "全选";
      return;
    }

    let bytes = 0;
    for (const id of state.selectedIds) {
      const p = state.photoMap.get(id);
      if (p) bytes += p.file_size || 0;
    }

    el.selectedCountBadge.textContent = `已选 ${count} 张`;
    el.selectedSizeText.textContent = formatBytes(bytes);
    el.selectionDock.classList.remove("hidden");
    el.dockNormalActions.classList.toggle("hidden", state.navMode === "trash");
    el.dockTrashActions.classList.toggle("hidden", state.navMode !== "trash");
    el.btnSelectAll.textContent = count === state.photos.length ? "取消全选" : `全选 (${state.photos.length})`;
  }

  function setupMarqueeDragSelection() {
    let dragging = false;
    let startX = 0;
    let startY = 0;
    let baseSelection = new Set();

    el.viewport.addEventListener("mousedown", (e) => {
      if (e.button !== 0) return;
      if (e.target.closest(".photo-tile") || e.target.closest(".date-select-btn") || e.target.closest("button")) {
        return;
      }
      const rect = el.viewport.getBoundingClientRect();
      startX = e.clientX - rect.left;
      startY = e.clientY - rect.top + el.viewport.scrollTop;
      baseSelection = e.shiftKey || e.ctrlKey || e.metaKey ? new Set(state.selectedIds) : new Set();
      dragging = true;
    });

    window.addEventListener("mousemove", (e) => {
      if (!dragging) return;
      const rect = el.viewport.getBoundingClientRect();
      const curX = Math.max(0, Math.min(el.viewport.clientWidth, e.clientX - rect.left));
      const curY = Math.max(0, e.clientY - rect.top + el.viewport.scrollTop);

      if (Math.abs(curX - startX) < 6 && Math.abs(curY - startY) < 6) return;

      const x1 = Math.min(startX, curX);
      const y1 = Math.min(startY, curY);
      const x2 = Math.max(startX, curX);
      const y2 = Math.max(startY, curY);

      el.marqueeBox.classList.remove("hidden");
      el.marqueeBox.style.left = `${x1}px`;
      el.marqueeBox.style.top = `${y1}px`;
      el.marqueeBox.style.width = `${x2 - x1}px`;
      el.marqueeBox.style.height = `${y2 - y1}px`;

      const canvasOffsetX = 20;
      const nextSel = new Set(baseSelection);
      for (const [pid, box] of state.tileLayoutMap.entries()) {
        const tx1 = box.left + canvasOffsetX;
        const ty1 = box.top;
        const tx2 = tx1 + box.size;
        const ty2 = ty1 + box.size;
        if (tx1 < x2 && tx2 > x1 && ty1 < y2 && ty2 > y1) {
          nextSel.add(pid);
        }
      }
      state.selectedIds = nextSel;
      syncMountedSelectionClasses();
      updateSelectionDock();
    });

    window.addEventListener("mouseup", () => {
      if (dragging) {
        dragging = false;
        el.marqueeBox.classList.add("hidden");
      }
    });
  }

  // ==================== Lightbox 与双层检查器 ====================
  async function openLightbox(index) {
    if (index < 0 || index >= state.photos.length) return;
    state.lightboxOpen = true;
    state.lightboxIndex = index;
    state.lightboxZoom = 1;
    applyLightboxZoom();
    stopLightboxLiveVideo();

    const p = state.photos[index];
    el.lightbox.classList.remove("hidden");
    el.lbFilename.textContent = p.file_name;

    const fmt = p.is_live ? `LIVE · ${(p.file_ext || "JPG").toUpperCase()}` : (p.file_ext || "JPG").toUpperCase();
    el.lbFormatBadge.textContent = fmt;
    el.lbFormatBadge.classList.remove("hidden");
    el.lbLiveBtn.classList.toggle("hidden", !(p.is_live && p.has_live_video));

    el.lbImage.classList.remove("hidden");
    el.lbImage.src = p.preview_url || `/api/v1/photos/${p.id}/preview`;

    renderInspector(p, null);

    try {
      const detail = await api(`/api/v1/photos/${p.id}`);
      if (state.lightboxOpen && state.photos[state.lightboxIndex]?.id === p.id) {
        renderInspector(p, detail);
      }
    } catch (_) {}
  }

  function closeLightbox() {
    stopLightboxLiveVideo();
    state.lightboxOpen = false;
    el.lightbox.classList.add("hidden");
    el.lbImage.src = "";
  }

  function toggleLightboxLiveVideo() {
    const p = state.photos[state.lightboxIndex];
    if (!p || !p.is_live || !p.has_live_video) return;

    if (!el.lbLiveVideo.classList.contains("hidden")) {
      stopLightboxLiveVideo();
      return;
    }

    el.lbImage.classList.add("hidden");
    el.lbLiveVideo.classList.remove("hidden");
    el.lbLiveBtn.classList.add("playing");
    el.lbLiveVideo.src = p.live_url || `/api/v1/photos/${p.id}/live`;
    el.lbLiveVideo.currentTime = 0;
    el.lbLiveVideo.play().catch(() => {});
    el.lbLiveVideo.onended = () => stopLightboxLiveVideo();
  }

  function stopLightboxLiveVideo() {
    el.lbLiveVideo.pause();
    el.lbLiveVideo.removeAttribute("src");
    el.lbLiveVideo.classList.add("hidden");
    el.lbImage.classList.remove("hidden");
    el.lbLiveBtn.classList.remove("playing");
  }

  function applyLightboxZoom() {
    el.lbMediaWrap.style.transform = `scale(${state.lightboxZoom})`;
    el.lbZoomText.textContent = `${Math.round(state.lightboxZoom * 100)}%`;
  }

  async function patchSinglePhotoTag(photoId, tag, targetState, noteText) {
    try {
      const res = await api(`/api/v1/photos/${photoId}/tags`, {
        method: "PATCH",
        body: { updates: [{ tag, state: targetState, note: noteText }] },
      });
      const p = state.photoMap.get(photoId);
      if (p) {
        p.tags = res.active_tags || [];
        p.tag_names = p.tags.map((t) => t.tag);
        p.category = p.tag_names[0] || "未分类";
      }
      const label = Icons.catLabel(tag);
      if (targetState === "active") toast(`已锁定「${label}」`);
      else if (targetState === "rejected") toast(`已排除「${label}」`);
      else toast(`已恢复「${label}」自动判定`);

      const detail = await api(`/api/v1/photos/${photoId}`);
      if (state.lightboxOpen && state.photos[state.lightboxIndex]?.id === photoId) {
        renderInspector(p || detail, detail);
      }
      await refreshBootstrap();
      renderVisibleVirtualRows(true);
    } catch (err) {
      toast(err.message);
    }
  }

  function renderInspector(p, detail) {
    const activeTags = detail?.tags || p.tags || [];
    const rejectedTags = detail?.rejected_overrides || [];

    // 1. 当前标签
    if (!activeTags.length) {
      el.lbTags.innerHTML = `<span class="empty-mini">无分类标签</span>`;
    } else {
      el.lbTags.innerHTML = activeTags
        .map((t) => {
          const isLocked = Boolean(t.is_user_override);
          const confPct = Math.round((t.confidence || 0) * 100);
          const leadIcon = isLocked ? Icons.svg("lock", 11) : Icons.catSvg(t.tag, 12);
          return `
            <span class="insp-tag-pill ${isLocked ? "user-locked" : ""}">
              <span class="tag-click" data-jump-tag="${escapeHtml(t.tag)}" title="查看全部">
                ${leadIcon}
                <span>${escapeHtml(Icons.catLabel(t.tag))}</span>
              </span>
              <span class="tag-conf">${isLocked ? "锁定" : `${confPct}%`}</span>
              <button class="tag-reject-btn" data-reject-tag="${escapeHtml(t.tag)}" title="排除误标">
                ${Icons.svg("close", 10)}
              </button>
            </span>
          `;
        })
        .join("");

      el.lbTags.querySelectorAll("[data-jump-tag]").forEach((sp) => {
        sp.addEventListener("click", () => {
          closeLightbox();
          state.navMode = "category";
          state.selectedTags = [sp.dataset.jumpTag];
          renderSidebar();
          loadPhotos();
        });
      });

      el.lbTags.querySelectorAll("[data-reject-tag]").forEach((btn) => {
        btn.addEventListener("click", (e) => {
          e.stopPropagation();
          patchSinglePhotoTag(p.id, btn.dataset.rejectTag, "rejected", "studio_ui_reject");
        });
      });
    }

    // 2. 已排除误标
    if (!rejectedTags.length) {
      el.lbRejectedBlock.classList.add("hidden");
    } else {
      el.lbRejectedBlock.classList.remove("hidden");
      el.lbRejectedTags.innerHTML = rejectedTags
        .map(
          (t) => `
            <span class="insp-rejected-pill">
              ${Icons.svg("ban", 11)}
              <span>${escapeHtml(Icons.catLabel(t.tag))}</span>
              <button data-unlock-tag="${escapeHtml(t.tag)}">恢复</button>
            </span>
          `
        )
        .join("");
      el.lbRejectedTags.querySelectorAll("[data-unlock-tag]").forEach((btn) => {
        btn.addEventListener("click", () => {
          patchSinglePhotoTag(p.id, btn.dataset.unlockTag, "auto", "studio_ui_unlock");
        });
      });
    }

    // 3. 拍摄地点
    const locObj =
      detail?.location ||
      (p.location_id
        ? {
            id: p.location_id,
            name: p.location_name,
            region: p.location_region,
            is_home: p.location_is_home,
            source: p.location_source,
            is_user_override: p.location_override,
          }
        : null);

    if (locObj && locObj.name) {
      const isLocLocked = Boolean(locObj.is_user_override);
      const locSvg = Icons.svg(locObj.is_home ? "home" : "mapPin", 13);
      const srcLabel = formatLocationSource(locObj.source, isLocLocked);
      const regionSuffix = locObj.region && locObj.region !== locObj.name ? ` · ${locObj.region}` : "";
      el.lbLocationBox.innerHTML = `
        <div class="insp-location-card ${isLocLocked ? "user-locked" : ""}">
          <div class="insp-location-jump" data-jump-loc="${locObj.id}" title="查看该地点相册">
            <div class="insp-location-name">${locSvg}<span>${escapeHtml(locObj.name)}${escapeHtml(regionSuffix)}</span></div>
            <div class="insp-location-meta">${escapeHtml(srcLabel)}</div>
          </div>
          <button class="insp-location-btn" id="lb-edit-location-btn">修改</button>
        </div>
      `;
      el.lbLocationBox.querySelector("[data-jump-loc]")?.addEventListener("click", () => {
        if (!locObj.id) return;
        closeLightbox();
        state.navMode = "location";
        state.activeLocationId = Number(locObj.id);
        state.selectedTags = [];
        state.activeFolderId = 0;
        state.selectedPersonIds = [];
        renderSidebar();
        loadPhotos();
      });
      $("#lb-edit-location-btn")?.addEventListener("click", () => {
        openAssignLocationModal([p.id], locObj.name, isLocLocked);
      });
    } else {
      el.lbLocationBox.innerHTML = `
        <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;">
          <span class="empty-mini" style="padding:0;">未记录地点</span>
          <button class="insp-location-btn" id="lb-add-location-btn">指定地点</button>
        </div>
      `;
      $("#lb-add-location-btn")?.addEventListener("click", () => {
        openAssignLocationModal([p.id], "", false);
      });
    }

    // 4. 同框人物
    const faces = detail?.faces || (p.persons || []).map((pe) => ({
      id: pe.avatar_face_id,
      person_id: pe.id,
      person_name: pe.name,
    }));

    if (!faces.length) {
      el.lbPersons.innerHTML = `<span class="empty-mini">无人物正脸</span>`;
    } else {
      el.lbPersons.innerHTML = faces
        .map((f) => {
          const av = f.id ? `/api/v1/faces/${f.id}/avatar` : "";
          return `
            <div class="insp-person-chip" data-pid="${f.person_id || 0}">
              ${av ? `<img src="${av}" alt="" />` : ""}
              <span>${escapeHtml(f.person_name)}</span>
            </div>
          `;
        })
        .join("");
      el.lbPersons.querySelectorAll(".insp-person-chip").forEach((chip) => {
        chip.addEventListener("click", () => {
          const pid = Number(chip.dataset.pid);
          if (!pid) return;
          closeLightbox();
          state.navMode = "person";
          state.selectedPersonIds = [pid];
          renderSidebar();
          loadPhotos();
        });
      });
    }

    // 5. 第一层精简概览 vs 第二层完整技术判据
    const exif = detail?.exif || {};
    const width = detail?.width || p.width || 0;
    const height = detail?.height || p.height || 0;
    const gpsLat = detail?.gps_lat ?? p.gps_lat;
    const gpsLon = detail?.gps_lon ?? p.gps_lon;
    const tripId = detail?.trip_id || p.trip_id;
    const allPaths = detail?.files
      ? detail.files.filter((f) => !f.is_missing).map((f) => f.file_path)
      : p.file_paths || [p.file_path];

    const deviceName = [exif.make, exif.model].filter(Boolean).join(" ") || "—";
    const summaryRows = [
      ["时间", (detail?.taken_at || p.taken_at || "—").replace("T", " ")],
      ["设备", deviceName],
      ["分辨率", width > 0 ? `${width} × ${height}` : "—"],
      ["体积", formatBytes(detail?.file_size || p.file_size)],
    ];
    if (el.lbExifSummary) {
      el.lbExifSummary.innerHTML = summaryRows
        .map(([k, v]) => `<dt>${escapeHtml(k)}</dt><dd>${escapeHtml(String(v || "—"))}</dd>`)
        .join("");
    }

    const evLines = [];
    for (const t of activeTags) {
      const ev = t.evidence;
      if (!ev) continue;
      const parts = [];
      if (ev.verified_human_faces !== undefined) parts.push(`真人脸 ${ev.verified_human_faces}`);
      if (ev.foreground_group_people !== undefined) parts.push(`前景 ${ev.foreground_group_people}人`);
      if (ev.trip_id) parts.push(`行程 ${ev.trip_id}`);
      if (ev.ocr_boxes !== undefined && ev.ocr_boxes > 0) parts.push(`文本行 ${ev.ocr_boxes}`);
      if (ev.margin !== undefined) parts.push(`裕度 +${ev.margin}`);
      if (ev.rejected_candidates && ev.rejected_candidates.length) {
        parts.push(`拦截: ${ev.rejected_candidates.map((r) => r.winning_group).join(",")}`);
      }
      if (ev.suppressed_tags && ev.suppressed_tags.length) {
        parts.push(`抑制: ${ev.suppressed_tags.map((s) => s.tag).join("/")}`);
      }
      evLines.push(
        `<div class="evidence-line"><b>[${escapeHtml(Icons.catLabel(t.tag))}]</b> <code>${escapeHtml(t.source)}</code>${
          parts.length ? " · " + escapeHtml(parts.join(" | ")) : ""
        }</div>`
      );
    }
    el.lbEvidence.innerHTML = evLines.length
      ? evLines.join("")
      : `<span class="empty-mini">无命中判据</span>`;

    const fullRows = [
      ["镜头", exif.lens || "—"],
      ["曝光", [exif.fnumber ? `f/${exif.fnumber}` : "", exif.exposure, exif.iso ? `ISO ${exif.iso}` : ""].filter(Boolean).join(" · ") || "—"],
      ["坐标", gpsLat !== null && gpsLat !== undefined ? `${gpsLat}, ${gpsLon}` : "无 GPS"],
      ["行程", tripId || "非行程"],
      ["哈希", `${p.id.slice(0, 16)}…`],
      ["路径", allPaths.join("\n")],
    ];
    el.lbExifList.innerHTML = fullRows
      .map(([k, v]) => `<dt>${escapeHtml(k)}</dt><dd>${escapeHtml(String(v || "—"))}</dd>`)
      .join("");
  }

  function formatLocationSource(source, isUserOverride) {
    if (isUserOverride || source === "manual" || source === "user") return "人工指定 · 永久锁定";
    if (source === "gps") return "GPS 离线解析";
    if (source === "trip_inherit") return "同行程自动继承";
    if (source === "folder_hint") return "目录地名识别";
    return "自动聚合";
  }

  function openAssignLocationModal(photoIds, initialName = "", showUnlock = false) {
    if (!photoIds || !photoIds.length) return;
    state.assignLocationTargetIds = photoIds;
    el.assignLocationTitle.textContent =
      photoIds.length > 1 ? `设置 ${photoIds.length} 张照片的地点` : "设置拍摄地点";
    el.assignLocationInput.value = initialName || "";
    $("#btn-reset-auto-location").classList.toggle("hidden", !showUnlock && photoIds.length <= 1 && !initialName);

    if (state.locations.length > 0) {
      el.existingLocationsPicksWrap.classList.remove("hidden");
      el.existingLocationsPicks.innerHTML = state.locations
        .map((loc) => {
          const iconSvg = Icons.svg(loc.is_home ? "home" : "mapPin", 12);
          return `<button type="button" class="facet-pill" data-pick-loc="${escapeHtml(loc.name)}">${iconSvg}<span>${escapeHtml(loc.name)} (${loc.photo_count})</span></button>`;
        })
        .join("");
      el.existingLocationsPicks.querySelectorAll("[data-pick-loc]").forEach((btn) => {
        btn.addEventListener("click", () => {
          el.assignLocationInput.value = btn.dataset.pickLoc;
          el.assignLocationInput.focus();
        });
      });
    } else {
      el.existingLocationsPicksWrap.classList.add("hidden");
    }

    el.assignLocationModal.classList.remove("hidden");
    setTimeout(() => el.assignLocationInput.focus(), 30);
  }

  async function submitAssignLocation(locationName) {
    const ids = state.assignLocationTargetIds;
    if (!ids || !ids.length) return;
    try {
      await api("/api/v1/studio/photos/location", {
        method: "POST",
        body: { photo_ids: ids, location_name: locationName },
      });
      el.assignLocationModal.classList.add("hidden");
      toast(locationName && locationName.trim() ? `已归入「${locationName.trim()}」` : "已恢复自动地点识别");

      if (state.selectedIds.size > 0 && ids.length > 1) {
        clearSelection();
      }
      await refreshBootstrap();
      await loadPhotos(false);

      if (state.lightboxOpen) {
        const cur = state.photos[state.lightboxIndex];
        if (cur) {
          const detail = await api(`/api/v1/photos/${cur.id}`);
          renderInspector(cur, detail);
        }
      }
    } catch (err) {
      toast(err.message);
    }
  }

  // ==================== 目录可视化浏览弹窗 ====================
  async function openFolderModal() {
    el.folderModal.classList.remove("hidden");
    await browseDirectory(state.fsCurrentPath || "");
  }

  async function browseDirectory(targetPath) {
    try {
      const q = targetPath ? `?path=${encodeURIComponent(targetPath)}` : "";
      const data = await api(`/api/v1/studio/fs/browse${q}`);
      state.fsCurrentPath = data.current;
      state.fsParentPath = data.parent || "";
      el.fsCurrentPath.textContent = data.current;
      el.folderPathInput.value = data.current;
      el.fsImgHint.textContent = data.direct_images > 0 ? `${data.direct_images}+ 张照片` : "";

      const shortcuts = data.shortcuts || [];
      el.fsShortcuts.innerHTML = shortcuts
        .map((s) => `<button class="facet-pill" data-path="${escapeHtml(s.path)}">${Icons.svg("hardDrive", 12)}<span>${escapeHtml(s.label)}</span></button>`)
        .join("");
      el.fsShortcuts.querySelectorAll(".facet-pill").forEach((b) => {
        b.addEventListener("click", () => browseDirectory(b.dataset.path));
      });

      if (!data.dirs || !data.dirs.length) {
        el.fsDirList.innerHTML = `<div class="empty-mini">无子目录，可直接点击下方「开始导入」</div>`;
      } else {
        el.fsDirList.innerHTML = data.dirs
          .map(
            (d) => `
            <div class="fs-dir-item" data-path="${escapeHtml(d.path)}">
              <span class="fs-dir-name">${Icons.svg("folder", 14)}<span>${escapeHtml(d.name)}</span></span>
              <span class="date-count">${d.image_hint_count > 0 ? `${d.image_hint_count}+ 张` : ""}</span>
            </div>
          `
          )
          .join("");
        el.fsDirList.querySelectorAll(".fs-dir-item").forEach((item) => {
          item.addEventListener("click", () => browseDirectory(item.dataset.path));
        });
      }
    } catch (err) {
      toast(err.message);
    }
  }

  // ==================== SSE 实时事件流 ====================
  function connectSSE() {
    const es = new EventSource("/api/v1/studio/events");
    let debounceTimer = null;

    const scheduleFullRefresh = (reloadGrid = false) => {
      if (debounceTimer) return;
      debounceTimer = setTimeout(async () => {
        debounceTimer = null;
        await refreshBootstrap();
        if (reloadGrid) await loadPhotos(false);
      }, 1000);
    };

    es.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data);
        if (msg.type === "job_progress") {
          state.activeJob = {
            job_id: msg.job_id,
            job_type: msg.stage || "scan",
            status: "running",
            processed_items: msg.processed || 0,
            total_items: msg.total || 0,
          };
          renderEngineAndJobStatus();
        } else if (msg.type === "scan_pass1_done") {
          scheduleFullRefresh(true);
        } else if (msg.type === "photo_updated") {
          const p = state.photoMap.get(msg.photo_id);
          if (p) {
            p.status = "indexed";
            p.ai_status = "done";
            p.tags = msg.tags || [];
            p.tag_names = msg.tag_names || [];
            p.face_count = msg.face_count || 0;
            const domTile = el.canvas.querySelector(`.photo-tile[data-id="${CSS.escape(p.id)}"]`);
            if (domTile) {
              const catEl = domTile.querySelector(".tile-cat");
              if (catEl) catEl.textContent = formatTileTagsText(p);
            }
          }
          scheduleFullRefresh(false);
        } else if (msg.type === "job_completed" || msg.type === "refuse_completed") {
          state.activeJob = null;
          renderEngineAndJobStatus();
          scheduleFullRefresh(true);
        } else if (msg.type === "job_failed") {
          state.activeJob = null;
          renderEngineAndJobStatus();
          toast(`任务异常: ${msg.error || "未知错误"}`);
        }
      } catch (_) {}
    };
  }

  // ==================== 交互与多层页签绑定 ====================
  function bindEvents() {
    // 左侧图库导航
    document.querySelectorAll(".nav-section > .nav-item").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.navMode = btn.dataset.nav;
        state.selectedTags = [];
        state.activeFolderId = 0;
        state.activeLocationId = 0;
        state.selectedPersonIds = [];
        state.activeTripId = "";
        clearSelection();
        renderSidebar();
        renderFacets();
        loadPhotos();
      });
    });

    // 多标签模式切换
    el.btnToggleMultiTag.addEventListener("click", () => {
      state.multiTagMode = !state.multiTagMode;
      if (!state.multiTagMode && state.selectedTags.length > 1) {
        state.selectedTags = [state.selectedTags[0]];
        loadPhotos();
      }
      renderSidebar();
    });

    el.btnToggleTagMatch.addEventListener("click", () => {
      state.tagMatchMode = state.tagMatchMode === "all" ? "any" : "all";
      renderSidebar();
      if (state.navMode === "category" && state.selectedTags.length > 0) {
        loadPhotos();
      }
    });

    // 筛选抽屉三层页签切换
    document.querySelectorAll("[data-filter-tab]").forEach((tabBtn) => {
      tabBtn.addEventListener("click", () => {
        const targetId = tabBtn.dataset.filterTab;
        document.querySelectorAll("[data-filter-tab]").forEach((b) => b.classList.toggle("active", b === tabBtn));
        document.querySelectorAll(".filter-tab-pane").forEach((pane) => pane.classList.toggle("active", pane.id === targetId));
      });
    });

    // Lightbox 检查器两层页签切换
    document.querySelectorAll("[data-insp-tab]").forEach((tabBtn) => {
      tabBtn.addEventListener("click", () => {
        const targetId = tabBtn.dataset.inspTab;
        document.querySelectorAll("[data-insp-tab]").forEach((b) => b.classList.toggle("active", b === tabBtn));
        document.querySelectorAll(".insp-tab-pane").forEach((pane) => pane.classList.toggle("active", pane.id === targetId));
      });
    });

    // 系统设置中心双栏页签切换
    document.querySelectorAll("[data-settings-tab]").forEach((tabBtn) => {
      tabBtn.addEventListener("click", () => {
        const targetId = tabBtn.dataset.settingsTab;
        document.querySelectorAll("[data-settings-tab]").forEach((b) => b.classList.toggle("active", b === tabBtn));
        document.querySelectorAll(".settings-tab-pane").forEach((pane) => pane.classList.toggle("active", pane.id === targetId));
      });
    });

    // 整理向导快捷跳转
    $("#btn-guide-unlocated")?.addEventListener("click", () => {
      el.reanalyzeModal.classList.add("hidden");
      state.navMode = "unlocated";
      state.activeLocationId = 0;
      state.selectedTags = [];
      state.activeFolderId = 0;
      state.selectedPersonIds = [];
      clearSelection();
      renderSidebar();
      loadPhotos();
    });
    $("#btn-guide-merge-loc")?.addEventListener("click", () => {
      el.reanalyzeModal.classList.add("hidden");
      el.btnMergeLocations.click();
    });
    $("#btn-guide-merge-person")?.addEventListener("click", () => {
      el.reanalyzeModal.classList.add("hidden");
      $("#btn-merge-persons").click();
    });

    // 地点：未记录 & 合并弹窗
    el.btnUnlocatedPhotos.addEventListener("click", () => {
      state.navMode = state.navMode === "unlocated" ? "all" : "unlocated";
      state.activeLocationId = 0;
      state.selectedTags = [];
      state.activeFolderId = 0;
      state.selectedPersonIds = [];
      clearSelection();
      renderSidebar();
      loadPhotos();
    });

    el.btnMergeLocations.addEventListener("click", () => {
      if (state.locations.length < 2) {
        toast("至少需要 2 个地点相册才能合并");
        return;
      }
      state.mergeLocationIds = [];
      el.mergeLocationsGrid.innerHTML = state.locations
        .map((loc) => {
          const coverSrc = loc.cover_photo_id
            ? `/api/v1/photos/${encodeURIComponent(loc.cover_photo_id)}/thumbnail`
            : "";
          const iconSvg = Icons.svg(loc.is_home ? "home" : "mapPin", 13);
          const sub = loc.region && loc.region !== loc.name ? loc.region : "地点相册";
          return `
            <div class="location-card" data-mlid="${loc.id}">
              <div class="location-thumb">
                ${coverSrc ? `<img src="${coverSrc}" alt="" />` : iconSvg}
              </div>
              <div class="location-info">
                <div class="location-title">${iconSvg}<span>${escapeHtml(loc.name)}</span></div>
                <div class="location-sub">${escapeHtml(sub)}</div>
              </div>
              <span class="location-count">${loc.photo_count}</span>
            </div>
          `;
        })
        .join("");

      el.mergeLocationsGrid.querySelectorAll(".location-card").forEach((c) => {
        c.addEventListener("click", () => {
          const id = Number(c.dataset.mlid);
          const idx = state.mergeLocationIds.indexOf(id);
          if (idx >= 0) state.mergeLocationIds.splice(idx, 1);
          else state.mergeLocationIds.push(id);
          c.classList.toggle("active", state.mergeLocationIds.includes(id));
        });
      });
      el.mergeLocationModal.classList.remove("hidden");
    });

    $("#btn-close-merge-location-modal").addEventListener("click", () => el.mergeLocationModal.classList.add("hidden"));
    $("#btn-cancel-merge-location").addEventListener("click", () => el.mergeLocationModal.classList.add("hidden"));
    $("#btn-confirm-merge-location").addEventListener("click", async () => {
      if (state.mergeLocationIds.length < 2) {
        toast("请至少点选 2 个地点卡片");
        return;
      }
      const [targetId, ...sourceIds] = state.mergeLocationIds;
      try {
        await api("/api/v1/studio/locations/merge", {
          method: "POST",
          body: { target_id: targetId, source_ids: sourceIds },
        });
        el.mergeLocationModal.classList.add("hidden");
        toast("地点已合并");
        state.activeLocationId = targetId;
        state.navMode = "location";
        await refreshBootstrap();
        await loadPhotos();
      } catch (err) {
        toast(err.message);
      }
    });

    // 指定地点弹窗
    $("#btn-batch-location").addEventListener("click", () => {
      const ids = Array.from(state.selectedIds);
      if (!ids.length) return;
      openAssignLocationModal(ids, "", true);
    });
    $("#btn-close-assign-location").addEventListener("click", () => el.assignLocationModal.classList.add("hidden"));
    $("#btn-cancel-assign-location").addEventListener("click", () => el.assignLocationModal.classList.add("hidden"));
    $("#btn-confirm-assign-location").addEventListener("click", () => {
      const val = el.assignLocationInput.value.trim();
      if (!val) {
        toast("请输入地点名称");
        return;
      }
      submitAssignLocation(val);
    });
    el.assignLocationInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        $("#btn-confirm-assign-location").click();
      }
    });
    $("#btn-reset-auto-location").addEventListener("click", () => submitAssignLocation(""));

    // 多人同框与人物合并
    $("#btn-toggle-multi-person").addEventListener("click", () => {
      state.multiPersonMode = !state.multiPersonMode;
      renderSidebar();
    });

    $("#btn-merge-persons").addEventListener("click", () => {
      if (state.persons.length < 2) {
        toast("至少需要 2 个人物聚类才能合并");
        return;
      }
      state.mergeSelectedIds = [];
      el.mergePersonsGrid.innerHTML = state.persons
        .map((p) => {
          const av = p.avatar_face_id ? `/api/v1/faces/${p.avatar_face_id}/avatar` : "";
          return `
            <div class="person-card" data-mpid="${p.id}">
              <div class="person-avatar-wrap">${av ? `<img src="${av}" alt="" />` : ""}</div>
              <div class="person-name">${escapeHtml(p.name)}</div>
              <div class="person-count">${p.photo_count} 张</div>
            </div>
          `;
        })
        .join("");
      el.mergePersonsGrid.querySelectorAll(".person-card").forEach((c) => {
        c.addEventListener("click", () => {
          const id = Number(c.dataset.mpid);
          const idx = state.mergeSelectedIds.indexOf(id);
          if (idx >= 0) state.mergeSelectedIds.splice(idx, 1);
          else state.mergeSelectedIds.push(id);
          c.classList.toggle("active", state.mergeSelectedIds.includes(id));
        });
      });
      el.mergeModal.classList.remove("hidden");
    });

    $("#btn-close-merge-modal").addEventListener("click", () => el.mergeModal.classList.add("hidden"));
    $("#btn-cancel-merge").addEventListener("click", () => el.mergeModal.classList.add("hidden"));
    $("#btn-confirm-merge").addEventListener("click", async () => {
      if (state.mergeSelectedIds.length < 2) {
        toast("请至少点选 2 个人物头像");
        return;
      }
      const [targetId, ...sourceIds] = state.mergeSelectedIds;
      try {
        await api("/api/v1/studio/persons/merge", {
          method: "POST",
          body: { target_id: targetId, source_ids: sourceIds },
        });
        el.mergeModal.classList.add("hidden");
        toast("人物已合并");
        state.selectedPersonIds = [];
        await refreshBootstrap();
        await loadPhotos(false);
      } catch (err) {
        toast(err.message);
      }
    });

    // 搜索与筛选
    el.btnModeKeyword.addEventListener("click", () => setSearchMode("keyword"));
    el.btnModeSemantic.addEventListener("click", () => setSearchMode("semantic"));

    let searchTimer = null;
    el.searchInput.addEventListener("input", () => {
      state.searchQ = el.searchInput.value;
      el.btnClearSearch.classList.toggle("hidden", !state.searchQ);
      clearTimeout(searchTimer);
      const delay = state.searchMode === "semantic" ? 360 : 180;
      searchTimer = setTimeout(() => {
        renderFacets();
        loadPhotos();
      }, delay);
    });

    el.btnClearSearch.addEventListener("click", () => {
      state.searchQ = "";
      el.searchInput.value = "";
      el.btnClearSearch.classList.add("hidden");
      renderFacets();
      loadPhotos();
    });

    el.btnToggleFilters.addEventListener("click", () => {
      el.advancedFilterPanel.classList.toggle("hidden");
      el.btnToggleFilters.classList.toggle("active", !el.advancedFilterPanel.classList.contains("hidden"));
    });

    $("#filter-format").addEventListener("change", (e) => { state.filterFormat = e.target.value; loadPhotos(); });
    $("#filter-orientation").addEventListener("change", (e) => { state.filterOrientation = e.target.value; loadPhotos(); });
    $("#filter-ai-status").addEventListener("change", (e) => { state.filterAiStatus = e.target.value; loadPhotos(); });
    $("#filter-min-faces").addEventListener("change", (e) => { state.filterMinFaces = Number(e.target.value); loadPhotos(); });
    $("#filter-date-from").addEventListener("change", (e) => { state.filterDateFrom = e.target.value; loadPhotos(); });
    $("#filter-date-to").addEventListener("change", (e) => { state.filterDateTo = e.target.value; loadPhotos(); });

    $("#btn-reset-filters").addEventListener("click", () => {
      state.searchQ = "";
      state.activeTripId = "";
      state.filterFormat = "";
      state.filterOrientation = "";
      state.filterAiStatus = "";
      state.filterMinFaces = 0;
      state.filterDateFrom = "";
      state.filterDateTo = "";
      el.searchInput.value = "";
      el.btnClearSearch.classList.add("hidden");
      $("#filter-format").value = "";
      $("#filter-orientation").value = "";
      $("#filter-ai-status").value = "";
      $("#filter-min-faces").value = "0";
      $("#filter-date-from").value = "";
      $("#filter-date-to").value = "";
      renderFacets();
      loadPhotos();
    });

    // 排序与缩放
    el.sortSelect.addEventListener("change", () => {
      state.sortBy = el.sortSelect.value;
      loadPhotos();
    });

    el.gridSizeSlider.addEventListener("input", () => {
      state.targetTileSize = Number(el.gridSizeSlider.value);
      rebuildVirtualLayout();
      renderVisibleVirtualRows(true);
    });

    let rafPending = false;
    el.viewport.addEventListener("scroll", () => {
      if (rafPending) return;
      rafPending = true;
      window.requestAnimationFrame(() => {
        rafPending = false;
        renderVisibleVirtualRows(false);
      });
    });

    window.addEventListener("resize", () => {
      rebuildVirtualLayout();
      renderVisibleVirtualRows(true);
    });

    setupMarqueeDragSelection();

    // 批量操作舱
    el.btnSelectAll.addEventListener("click", () => {
      if (state.selectedIds.size === state.photos.length && state.photos.length > 0) {
        clearSelection();
      } else {
        state.photos.forEach((p) => state.selectedIds.add(p.id));
        syncMountedSelectionClasses();
        updateSelectionDock();
      }
    });

    $("#btn-clear-selection").addEventListener("click", clearSelection);

    el.batchAddTagSelect.addEventListener("change", async () => {
      const tag = el.batchAddTagSelect.value;
      if (!tag || !state.selectedIds.size) return;
      const ids = Array.from(state.selectedIds);
      el.batchAddTagSelect.value = "";
      try {
        await api("/api/v1/studio/photos/tags/batch", {
          method: "POST",
          body: { photo_ids: ids, tag, state: "active", note: "studio_batch_active" },
        });
        toast(`已为 ${ids.length} 张照片锁定「${Icons.catLabel(tag)}」`);
        clearSelection();
        await refreshBootstrap();
        await loadPhotos(false);
      } catch (err) {
        toast(err.message);
      }
    });

    el.batchRejectTagSelect.addEventListener("change", async () => {
      const tag = el.batchRejectTagSelect.value;
      if (!tag || !state.selectedIds.size) return;
      const ids = Array.from(state.selectedIds);
      el.batchRejectTagSelect.value = "";
      try {
        await api("/api/v1/studio/photos/tags/batch", {
          method: "POST",
          body: { photo_ids: ids, tag, state: "rejected", note: "studio_batch_reject" },
        });
        toast(`已排除 ${ids.length} 张照片的「${Icons.catLabel(tag)}」`);
        clearSelection();
        await refreshBootstrap();
        await loadPhotos(false);
      } catch (err) {
        toast(err.message);
      }
    });

    $("#btn-batch-reanalyze").addEventListener("click", async () => {
      const ids = Array.from(state.selectedIds);
      if (!ids.length) return;
      try {
        await api("/api/v1/studio/reanalyze", {
          method: "POST",
          body: { photo_ids: ids, run_async: true },
        });
        toast(`已提交 ${ids.length} 张照片重新分析`);
        clearSelection();
        await refreshBootstrap();
      } catch (err) {
        toast(err.message);
      }
    });

    $("#btn-batch-trash").addEventListener("click", async () => {
      const ids = Array.from(state.selectedIds);
      if (!ids.length) return;
      try {
        const res = await api("/api/v1/studio/photos/trash", {
          method: "POST",
          body: { photo_ids: ids },
        });
        toast(`已移入回收站 (${res.trashed} 张)`);
        clearSelection();
        await refreshBootstrap();
        await loadPhotos(false);
      } catch (err) {
        toast(err.message);
      }
    });

    $("#btn-batch-restore").addEventListener("click", async () => {
      const ids = Array.from(state.selectedIds);
      if (!ids.length) return;
      try {
        const res = await api("/api/v1/studio/photos/restore", {
          method: "POST",
          body: { photo_ids: ids },
        });
        toast(`已还原 ${res.restored} 张照片`);
        clearSelection();
        await refreshBootstrap();
        await loadPhotos(false);
      } catch (err) {
        toast(err.message);
      }
    });

    $("#btn-batch-purge").addEventListener("click", async () => {
      const ids = Array.from(state.selectedIds);
      if (!ids.length) return;
      if (!window.confirm(`从图库移除这 ${ids.length} 条记录？（不删除磁盘原文件）`)) return;
      try {
        const res = await api("/api/v1/studio/photos/remove", {
          method: "POST",
          body: { photo_ids: ids, delete_disk: false },
        });
        toast(`已移除 ${res.removed_from_db} 条记录`);
        clearSelection();
        await refreshBootstrap();
        await loadPhotos(false);
      } catch (err) {
        toast(err.message);
      }
    });

    el.btnEmptyTrash.addEventListener("click", async () => {
      if (!state.photos.length) return;
      if (!window.confirm(`清空回收站全部 ${state.photos.length} 条记录？（不删除磁盘原文件）`)) return;
      const ids = state.photos.map((p) => p.id);
      try {
        await api("/api/v1/studio/photos/remove", {
          method: "POST",
          body: { photo_ids: ids, delete_disk: false },
        });
        toast("回收站已清空");
        clearSelection();
        await refreshBootstrap();
        await loadPhotos();
      } catch (err) {
        toast(err.message);
      }
    });

    // 秒级重融合 & 系统设置中心
    const triggerInstantRefuse = async () => {
      toast("正在刷新分类与地点规则…");
      try {
        const res = await api("/api/v1/admin/refuse", { method: "POST" });
        toast(`刷新完成：更新 ${res.refused_photos} 张 (${res.elapsed_sec}s)`);
        await refreshBootstrap();
        await loadPhotos(false);
      } catch (err) {
        toast(err.message);
      }
    };

    el.btnInstantRefuse.addEventListener("click", triggerInstantRefuse);
    $("#btn-modal-refuse").addEventListener("click", async () => {
      el.reanalyzeModal.classList.add("hidden");
      await triggerInstantRefuse();
    });

    el.btnReanalyzeMenu.addEventListener("click", () => {
      $("#card-reanalyze-current-folder")?.classList.toggle(
        "hidden",
        state.navMode !== "folder" || !state.activeFolderId
      );
      el.reanalyzeModal.classList.remove("hidden");
    });

    $("#btn-close-reanalyze-modal").addEventListener("click", () => el.reanalyzeModal.classList.add("hidden"));

    $("#btn-reanalyze-current-folder").addEventListener("click", async () => {
      if (!state.activeFolderId) return;
      el.reanalyzeModal.classList.add("hidden");
      try {
        await api(`/api/v1/studio/folders/${state.activeFolderId}/scan`, { method: "POST" });
        toast("已启动当前目录增量扫描");
        await refreshBootstrap();
      } catch (err) {
        toast(err.message);
      }
    });

    $("#btn-reanalyze-all").addEventListener("click", async () => {
      if (!window.confirm("对全库照片重新执行 GPU 特征提取？（人工锁定的标签与地点不会丢失）")) return;
      el.reanalyzeModal.classList.add("hidden");
      try {
        await api("/api/v1/studio/reanalyze", {
          method: "POST",
          body: { all: true, run_async: true },
        });
        toast("已启动全库重新推理任务");
        await refreshBootstrap();
      } catch (err) {
        toast(err.message);
      }
    });

    $("#btn-trigger-reindex").addEventListener("click", async () => {
      const targetModel = el.reindexModelSelect.value;
      if (!targetModel) return;
      el.reanalyzeModal.classList.add("hidden");
      toast(`已启动「${targetModel}」后台无感热切换…`);
      try {
        await api("/api/v1/admin/reindex", {
          method: "POST",
          body: {
            target_embedding_model_id: targetModel,
            activate_on_complete: true,
            run_async: true,
          },
        });
        await refreshBootstrap();
      } catch (err) {
        toast(err.message);
      }
    });

    // 目录导入弹窗
    $("#btn-open-add-folder").addEventListener("click", openFolderModal);
    $("#btn-empty-add-folder").addEventListener("click", openFolderModal);
    $("#btn-close-folder-modal").addEventListener("click", () => el.folderModal.classList.add("hidden"));
    $("#btn-fs-up").addEventListener("click", () => {
      if (state.fsParentPath) browseDirectory(state.fsParentPath);
    });

    $("#btn-confirm-add-folder").addEventListener("click", async () => {
      const p = el.folderPathInput.value.trim();
      if (!p) {
        toast("请输入或选择目录路径");
        return;
      }
      const btn = $("#btn-confirm-add-folder");
      btn.disabled = true;
      btn.textContent = "提交中…";
      try {
        await api("/api/v1/studio/folders", {
          method: "POST",
          body: { path: p, run_async: true },
        });
        el.folderModal.classList.add("hidden");
        toast("目录已导入，后台自动索引中…");
        await refreshBootstrap();
        await loadPhotos();
      } catch (err) {
        toast(err.message);
      } finally {
        btn.disabled = false;
        btn.textContent = "开始导入";
      }
    });

    // Lightbox 工具栏
    $("#lb-close").addEventListener("click", closeLightbox);
    $("#lb-prev").addEventListener("click", () => {
      if (state.lightboxIndex > 0) openLightbox(state.lightboxIndex - 1);
    });
    $("#lb-next").addEventListener("click", () => {
      if (state.lightboxIndex + 1 < state.photos.length) openLightbox(state.lightboxIndex + 1);
    });
    el.lbLiveBtn.addEventListener("click", toggleLightboxLiveVideo);

    $("#lb-zoom-in").addEventListener("click", () => {
      state.lightboxZoom = Math.min(4, +(state.lightboxZoom + 0.25).toFixed(2));
      applyLightboxZoom();
    });
    $("#lb-zoom-out").addEventListener("click", () => {
      state.lightboxZoom = Math.max(0.5, +(state.lightboxZoom - 0.25).toFixed(2));
      applyLightboxZoom();
    });
    $("#lb-zoom-reset").addEventListener("click", () => {
      state.lightboxZoom = 1;
      applyLightboxZoom();
    });

    $("#lightbox-stage").addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        const delta = e.deltaY < 0 ? 0.15 : -0.15;
        state.lightboxZoom = Math.min(4, Math.max(0.5, +(state.lightboxZoom + delta).toFixed(2)));
        applyLightboxZoom();
      },
      { passive: false }
    );

    $("#lb-toggle-info").addEventListener("click", (e) => {
      state.inspectorOpen = !state.inspectorOpen;
      el.lbInspector.classList.toggle("hidden", !state.inspectorOpen);
      el.lightbox.classList.toggle("no-inspector", !state.inspectorOpen);
      e.currentTarget.classList.toggle("active", state.inspectorOpen);
    });

    el.lbAddTagSelect.addEventListener("change", async () => {
      const p = state.photos[state.lightboxIndex];
      const tag = el.lbAddTagSelect.value;
      el.lbAddTagSelect.value = "";
      if (!p || !tag) return;
      await patchSinglePhotoTag(p.id, tag, "active", "studio_ui_manual_add");
    });

    $("#lb-reanalyze-one").addEventListener("click", async () => {
      const p = state.photos[state.lightboxIndex];
      if (!p) return;
      try {
        await api("/api/v1/studio/reanalyze", {
          method: "POST",
          body: { photo_ids: [p.id], run_async: true },
        });
        toast("已提交重新分析");
        await refreshBootstrap();
      } catch (err) {
        toast(err.message);
      }
    });

    $("#lb-delete-one").addEventListener("click", async () => {
      const p = state.photos[state.lightboxIndex];
      if (!p) return;
      try {
        if (state.navMode === "trash") {
          await api("/api/v1/studio/photos/remove", {
            method: "POST",
            body: { photo_ids: [p.id], delete_disk: false },
          });
          toast("已移除记录");
        } else {
          await api("/api/v1/studio/photos/trash", {
            method: "POST",
            body: { photo_ids: [p.id] },
          });
          toast("已移入回收站");
        }
        const nextIdx = state.lightboxIndex;
        await refreshBootstrap();
        await loadPhotos(false);
        if (state.photos.length === 0) closeLightbox();
        else openLightbox(Math.min(nextIdx, state.photos.length - 1));
      } catch (err) {
        toast(err.message);
      }
    });

    // 外观切换 + 点击遮罩关闭弹窗
    $("#btn-toggle-theme").addEventListener("click", () => {
      const html = document.documentElement;
      const next = html.getAttribute("data-theme") === "dark" ? "light" : "dark";
      html.setAttribute("data-theme", next);
      $("#theme-icon").innerHTML = Icons.svg(next === "dark" ? "moon" : "sun", 14);
    });

    document.querySelectorAll(".modal-backdrop").forEach((backdrop) => {
      backdrop.addEventListener("click", (e) => {
        if (e.target === backdrop) backdrop.classList.add("hidden");
      });
    });

    // 全局快捷键
    window.addEventListener("keydown", (e) => {
      if (e.target.matches("input, textarea, select")) {
        if (e.key === "Escape") e.target.blur();
        return;
      }

      if (state.lightboxOpen) {
        if (e.key === "Escape") closeLightbox();
        else if (e.key === "ArrowLeft" && state.lightboxIndex > 0) openLightbox(state.lightboxIndex - 1);
        else if (e.key === "ArrowRight" && state.lightboxIndex + 1 < state.photos.length) openLightbox(state.lightboxIndex + 1);
        else if (e.key === " ") {
          e.preventDefault();
          toggleLightboxLiveVideo();
        } else if (e.key === "Delete" || e.key === "Backspace") {
          $("#lb-delete-one").click();
        }
        return;
      }

      if (e.key === "Escape") {
        if (!el.folderModal.classList.contains("hidden")) el.folderModal.classList.add("hidden");
        else if (!el.reanalyzeModal.classList.contains("hidden")) el.reanalyzeModal.classList.add("hidden");
        else if (!el.mergeModal.classList.contains("hidden")) el.mergeModal.classList.add("hidden");
        else if (!el.mergeLocationModal.classList.contains("hidden")) el.mergeLocationModal.classList.add("hidden");
        else if (!el.assignLocationModal.classList.contains("hidden")) el.assignLocationModal.classList.add("hidden");
        else clearSelection();
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "a") {
        e.preventDefault();
        state.photos.forEach((p) => state.selectedIds.add(p.id));
        syncMountedSelectionClasses();
        updateSelectionDock();
      } else if ((e.key === "Delete" || e.key === "Backspace") && state.selectedIds.size > 0) {
        if (state.navMode === "trash") $("#btn-batch-purge").click();
        else $("#btn-batch-trash").click();
      }
    });
  }

  function formatChineseDate(isoDate) {
    if (!isoDate || isoDate.length < 10) return isoDate || "未知日期";
    const [y, m, d] = isoDate.split("-");
    if (!y || !m || !d) return isoDate;
    return `${y}年${Number(m)}月${Number(d)}日`;
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  document.addEventListener("DOMContentLoaded", init);
})();
