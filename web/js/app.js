(() => {
  "use strict";

  // Icon map for known business categories; any newly added category in taxonomy.yaml automatically gets 🏷️
  const CATEGORY_ICONS = {
    "人物": "👤",
    "合照": "👨‍👩‍👧‍👦",
    "是否手机截图": "📱",
    "文档": "📄",
    "风景": "🏞️",
    "宠物": "🐾",
    "植物": "🌿",
    "天空": "☁️",
    "旅游照片": "✈️",
    "美食/饮品": "🍽️",
  };

  const state = {
    categories: [],
    availableEmbeddingModels: [],
    stats: null,
    folders: [],
    persons: [],
    facets: null,
    health: null,
    activeJob: null,

    // Navigation & multi-tag filter state
    navMode: "all", // all | live | heic | raw | untagged | trash | category | folder | person
    selectedTags: [],
    multiTagMode: false,
    tagMatchMode: "all", // all (AND) | any (OR)
    activeFolderId: 0,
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

    // Multi-selection state (stores blake3 photo_id strings!)
    selectedIds: new Set(),
    lastClickedIndex: -1,

    // Virtual Grid geometry
    targetTileSize: 200,
    gap: 10,
    virtualRows: [],
    rowOffsets: [],
    totalCanvasHeight: 0,
    tileLayoutMap: new Map(), // photoId (string) -> { top, left, size, index }
    mountedRows: new Map(),   // rowIndex -> DOM element

    // Lightbox state
    lightboxOpen: false,
    lightboxIndex: -1,
    lightboxZoom: 1,
    inspectorOpen: true,

    // Folder browser state
    fsCurrentPath: "",
    fsParentPath: "",

    // Merge persons modal
    mergeSelectedIds: [],
  };

  const $ = (sel) => document.querySelector(sel);
  const el = {
    categoryNavList: $("#category-nav-list"),
    tagHintBar: $("#tag-hint-bar"),
    btnToggleMultiTag: $("#btn-toggle-multi-tag"),
    btnToggleTagMatch: $("#btn-toggle-tag-match"),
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
    lbPersons: $("#lb-persons"),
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
    toastContainer: $("#toast-container"),
  };

  let jobPollTimer = null;

  function toast(msg, duration = 3200) {
    const div = document.createElement("div");
    div.className = "toast";
    div.textContent = msg;
    el.toastContainer.appendChild(div);
    setTimeout(() => div.remove(), duration);
  }

  function catIcon(name) {
    return CATEGORY_ICONS[name] || "🏷️";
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

  // ==================== 初始化与元数据刷新 ====================
  async function init() {
    bindEvents();
    await refreshBootstrap();
    await loadPhotos();
    connectSSE();
  }

  function populateDynamicSelects() {
    const optsHtml = state.categories
      .map((name) => `<option value="${escapeHtml(name)}">${catIcon(name)} ${escapeHtml(name)}</option>`)
      .join("");

    el.batchAddTagSelect.innerHTML = `<option value="">+ 批量添加锁定标签...</option>` + optsHtml;
    el.batchRejectTagSelect.innerHTML = `<option value="">🚫 批量永久排除误标...</option>` + optsHtml;
    el.lbAddTagSelect.innerHTML = `<option value="">+ 手动补充并锁定标签...</option>` + optsHtml;

    const activeEmb = state.health?.models_runtime?.active_models?.embedding || "";
    if (state.availableEmbeddingModels.length) {
      el.reindexModelSelect.innerHTML = state.availableEmbeddingModels
        .map(
          (mid) =>
            `<option value="${escapeHtml(mid)}" ${mid === activeEmb ? "selected" : ""}>${escapeHtml(mid)}${
              mid === activeEmb ? " (当前生效)" : ""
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

  function renderSidebar() {
    const st = state.stats || {
      total_photos: 0,
      total_bytes: 0,
      live_count: 0,
      heic_count: 0,
      raw_count: 0,
      untagged_count: 0,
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

    // Multi-tag combination toggle UI
    el.btnToggleMultiTag.classList.toggle("active", state.multiTagMode);
    el.btnToggleTagMatch.classList.toggle("hidden", !state.multiTagMode);
    el.btnToggleTagMatch.textContent = state.tagMatchMode === "all" ? "交集 AND" : "并集 OR";
    el.btnToggleTagMatch.classList.toggle("active", state.tagMatchMode === "all");

    if (state.multiTagMode) {
      el.tagHintBar.classList.remove("hidden");
      el.tagHintBar.textContent =
        state.selectedTags.length > 0
          ? `已选 ${state.selectedTags.length} 个标签 (${state.tagMatchMode === "all" ? "同时满足" : "满足任一"})`
          : "组合筛选模式：依次点击多个分类标签（如：旅游照片 + 合照）";
    } else {
      el.tagHintBar.classList.add("hidden");
    }

    // Dynamic 9+ Categories list
    el.categoryNavList.innerHTML = state.categories
      .map((name) => {
        const cnt = (st.categories && st.categories[name]) || 0;
        const isAct = state.navMode === "category" && state.selectedTags.includes(name);
        return `
          <button class="nav-item ${isAct ? "active" : ""}" data-cat="${escapeHtml(name)}">
            <span class="nav-icon">${catIcon(name)}</span>
            <span class="nav-label">${escapeHtml(name)}</span>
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

    // Persons avatar wall
    $("#btn-toggle-multi-person").classList.toggle("active", state.multiPersonMode);
    if (state.multiPersonMode) {
      el.personHintBar.classList.remove("hidden");
      el.personHintBar.textContent =
        state.selectedPersonIds.length > 0
          ? `已选 ${state.selectedPersonIds.length} 人同框检索（再次点击头像可取消）`
          : "多人同框模式：依次点击 2 个或更多头像查找他们的合照";
    } else {
      el.personHintBar.classList.add("hidden");
    }

    if (!state.persons.length) {
      el.personsGrid.innerHTML = `<div class="empty-mini">分析真实人物照片后自动生成头像墙</div>`;
    } else {
      el.personsGrid.innerHTML = state.persons
        .map((p) => {
          const active = state.selectedPersonIds.includes(p.id);
          const avSrc = p.avatar_face_id ? `/api/v1/faces/${p.avatar_face_id}/avatar` : "";
          return `
            <div class="person-card ${active ? "active" : ""}" data-pid="${p.id}">
              <button class="person-edit-btn" data-rename="${p.id}" data-name="${escapeHtml(p.name)}" title="重命名人物">✎</button>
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
          const newName = window.prompt("输入该人物的姓名或称呼（如：妈妈、小明）：", oldName);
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

    // Folders list
    if (!state.folders.length) {
      el.foldersList.innerHTML = `<div class="empty-mini">点击右上角「+ 添加目录」导入照片</div>`;
    } else {
      el.foldersList.innerHTML = state.folders
        .map((f) => {
          const active = state.navMode === "folder" && state.activeFolderId === f.id;
          return `
            <div class="folder-row ${active ? "active" : ""}" data-fid="${f.id}">
              <span>📁</span>
              <div class="folder-meta">
                <div class="folder-name" title="${escapeHtml(f.path)}">${escapeHtml(f.name)}</div>
                <div class="folder-sub">${f.analyzed_count}/${f.photo_count} 已索引 · ${escapeHtml(f.path)}</div>
              </div>
              <div class="folder-actions">
                <button class="mini-icon-btn" data-scan="${f.id}" title="增量扫描新照片（已有哈希与人工标签自动保留）">🔄</button>
                <button class="mini-icon-btn" data-rm="${f.id}" title="从图库移除此文件夹（绝不删除磁盘原文件）">✕</button>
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
          toast("已提交两阶段增量扫描（blake3 去重，仅新图跑 GPU）...");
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
          if (!window.confirm("确定从图库列表移除此文件夹吗？（不会触碰硬盘上的任何原照片，且历史标签记忆仍会保留）")) {
            return;
          }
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

  function renderFacets() {
    const fc = state.facets;
    if (!fc) return;

    // Travel Trip Sessions
    const tripsContainer = $("#facet-trips");
    if (!fc.trips || !fc.trips.length) {
      $("#facets-trips-row").classList.add("hidden");
    } else {
      $("#facets-trips-row").classList.remove("hidden");
      tripsContainer.innerHTML = fc.trips
        .map((tr) => {
          const act = state.activeTripId === tr.trip_id;
          const dateSpan = `${(tr.start_at || "").slice(0, 10)} ~ ${(tr.end_at || "").slice(5, 10)}`;
          const dist = tr.dist_from_home_km ? `离常驻地 ${Math.round(tr.dist_from_home_km)}km` : "";
          return `<button class="facet-pill ${act ? "active" : ""}" data-trip="${escapeHtml(tr.trip_id)}">✈️ ${escapeHtml(dateSpan)} · ${escapeHtml(dist)} (${tr.photo_count}张)</button>`;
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

    // Cameras
    const camContainer = $("#facet-cameras");
    if (!fc.cameras || !fc.cameras.length) {
      $("#facets-cameras-row").classList.add("hidden");
    } else {
      $("#facets-cameras-row").classList.remove("hidden");
      camContainer.innerHTML = fc.cameras
        .map((c) => {
          const act = state.searchMode === "keyword" && state.searchQ.toLowerCase().includes(c.model.toLowerCase());
          return `<button class="facet-pill ${act ? "active" : ""}" data-kw="${escapeHtml(c.model)}">📷 ${escapeHtml(c.model)} (${c.count})</button>`;
        })
        .join("");
      camContainer.querySelectorAll(".facet-pill").forEach((b) => {
        b.addEventListener("click", () => {
          setSearchMode("keyword", false);
          toggleSearchKeyword(b.dataset.kw);
        });
      });
    }

    // Tags pills (supports toggling multi-tag combination directly!)
    const tagContainer = $("#facet-tags");
    if (!fc.top_tags || !fc.top_tags.length) {
      $("#facets-tags-row").classList.add("hidden");
    } else {
      $("#facets-tags-row").classList.remove("hidden");
      tagContainer.innerHTML = fc.top_tags
        .map((t) => {
          const act = state.navMode === "category" && state.selectedTags.includes(t.tag);
          return `<button class="facet-pill ${act ? "active" : ""}" data-tag="${escapeHtml(t.tag)}">${catIcon(t.tag)} ${escapeHtml(t.tag)} (${t.count})</button>`;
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
    if (mode === "semantic") {
      el.searchInput.placeholder =
        "SigLIP 2 自然语言语义搜图：如 \"a tabby cat\"、\"sunset over mountain lake\"、\"paper invoice\"...";
    } else {
      el.searchInput.placeholder =
        "数据库检索：输入标签、人物名、相机型号、文件夹、日期 (支持多词空格组合)...";
    }
    if (reload && state.searchQ.trim()) {
      loadPhotos();
    }
  }

  function renderEngineAndJobStatus() {
    const rt = state.health?.models_runtime || {};
    const mem = state.health?.unified_memory || {};
    const activeEmb = rt.active_models?.embedding || "siglip2_base_fp16";
    const loadedBackends = rt.loaded_embedding_models || {};
    const backendTag = loadedBackends[activeEmb] || "就绪 (按需唤醒)";
    const memText =
      mem.MemAvailable && mem.MemTotal
        ? `统一内存余量 ${mem.MemAvailable} / ${mem.MemTotal} GiB`
        : "单 CUDA Context 引擎就绪";

    const job = state.activeJob;
    if (job && job.status === "running") {
      el.modelDot.className = "status-dot loading";
      el.modelStatusText.textContent = `${activeEmb} · 正在执行 ${job.job_type}`;
      const tot = job.total_items || 0;
      const cur = job.processed_items || 0;
      el.queueStatusText.textContent =
        tot > 0 ? `GPU 批处理进度 ${cur} / ${tot} 张 · ${memText}` : `Pass 1 扫描与行程聚类中 · ${memText}`;
      el.aiProgressTrack.classList.remove("hidden");
      const pct = tot > 0 ? Math.min(100, Math.round((cur / tot) * 100)) : 18;
      el.aiProgressFill.style.width = `${Math.max(6, pct)}%`;
    } else {
      el.modelDot.className = "status-dot ready";
      el.modelStatusText.textContent = `${activeEmb} (${backendTag})`;
      const totalIndexed = state.stats?.indexed_count || 0;
      el.queueStatusText.textContent =
        totalIndexed > 0 ? `已持久索引 ${totalIndexed} 张 · ${memText}` : memText;
      el.aiProgressTrack.classList.add("hidden");
    }
  }

  // ==================== 数据库 & 语义向量检索加载 ====================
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
    } catch (err) {
      toast(`查询照片库失败: ${err.message}`);
    }
  }

  function updateViewHeader() {
    let title = "全部照片";
    if (state.navMode === "live") title = "Apple Live 实况照片";
    else if (state.navMode === "heic") title = "苹果 HEIC 高效格式照片";
    else if (state.navMode === "raw") title = "相机专业 RAW 照片";
    else if (state.navMode === "untagged") title = "未命中分类照片";
    else if (state.navMode === "trash") title = "安全回收站 (不触碰 NAS 原文件)";
    else if (state.navMode === "category") {
      const joiner = state.tagMatchMode === "all" ? " ∩ " : " ∪ ";
      title = state.selectedTags.map((t) => `${catIcon(t)} ${t}`).join(joiner) || "分类";
    } else if (state.navMode === "folder") {
      const f = state.folders.find((x) => x.id === state.activeFolderId);
      title = f ? `📁 ${f.name}` : "文件夹";
    } else if (state.navMode === "person") {
      const names = state.selectedPersonIds.map(
        (id) => state.persons.find((p) => p.id === id)?.name || `人物 ${id}`
      );
      title = names.length > 1 ? `👥 ${names.join(" + ")} 同框合照` : `👤 ${names[0] || "人物"}`;
    }

    el.viewTitle.textContent = title;
    el.viewSubtitle.textContent = `共 ${state.totalCount} 张 · ${formatBytes(state.totalBytes)}`;
    el.btnEmptyTrash.classList.toggle("hidden", state.navMode !== "trash" || state.totalCount === 0);

    const chips = [];
    if (state.searchQ) {
      const prefix = state.searchMode === "semantic" ? "🧠 AI语义" : "🗂️ 关键词";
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
        label: `行程: ${state.activeTripId}`,
        clear: () => {
          state.activeTripId = "";
        },
      });
    }
    if (state.filterFormat) {
      chips.push({
        label: `格式: ${state.filterFormat.toUpperCase()}`,
        clear: () => {
          state.filterFormat = "";
          $("#filter-format").value = "";
        },
      });
    }
    if (state.filterOrientation) {
      chips.push({
        label: `构图: ${state.filterOrientation}`,
        clear: () => {
          state.filterOrientation = "";
          $("#filter-orientation").value = "";
        },
      });
    }
    if (state.filterAiStatus) {
      chips.push({
        label: `状态: ${state.filterAiStatus === "done" ? "已索引" : "待处理"}`,
        clear: () => {
          state.filterAiStatus = "";
          $("#filter-ai-status").value = "";
        },
      });
    }
    if (state.filterMinFaces > 0) {
      chips.push({
        label: `人数 ≥ ${state.filterMinFaces}`,
        clear: () => {
          state.filterMinFaces = 0;
          $("#filter-min-faces").value = "0";
        },
      });
    }
    if (state.filterDateFrom || state.filterDateTo) {
      chips.push({
        label: `日期: ${state.filterDateFrom || "..."} ~ ${state.filterDateTo || "..."}`,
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
      span.innerHTML = `${escapeHtml(ch.label)} <b>✕</b>`;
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
        el.emptyTitle.textContent = "开始构建你的本地高精度智能相册";
        el.emptyDesc.innerHTML =
          "点击下方按钮挂载 NAS 只读共享目录或本地相册文件夹，也可一键导入内置 11 类难例测试集体验防误判分类效果。<br/>所有分类信号与人工纠偏结果均持久存储在本地 SQLite + LanceDB 中。";
        $("#btn-empty-add-folder").classList.remove("hidden");
      } else {
        el.emptyTitle.textContent = state.navMode === "trash" ? "安全回收站是空的" : "当前筛选条件下没有匹配的照片";
        el.emptyDesc.textContent = "你可以尝试切换左侧分类标签、调整交集/并集模式或清空检索条件。";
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
          height: 44,
          date: g.date,
          photoIds: g.items.map((x) => x.id),
        });
        y += 44;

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
      <button class="date-select-btn">全选当天</button>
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
    if (p.ai_status !== "done") return "待推理...";
    if (!p.tag_names || !p.tag_names.length) return "未命中标签";
    return p.tag_names.slice(0, 3).join(" · ") + (p.tag_names.length > 3 ? ` +${p.tag_names.length - 3}` : "");
  }

  function createTilesRowDom(row) {
    const wrapper = document.createElement("div");
    for (const t of row.tiles) {
      const p = t.photo;
      const tile = document.createElement("div");
      tile.className = "photo-tile" + (state.selectedIds.has(p.id) ? " selected" : "");
      tile.dataset.id = String(p.id);
      tile.style.top = `${row.top}px`;
      tile.style.left = `${t.left}px`;
      tile.style.width = `${t.size}px`;
      tile.style.height = `${t.size}px`;

      const badges = [];
      if (p.similarity !== null && p.similarity !== undefined) {
        badges.push(`<span class="badge-pill badge-sim">相似度 ${(p.similarity * 100).toFixed(1)}%</span>`);
      }
      if (p.is_live) {
        badges.push(`<span class="badge-pill badge-live" title="悬停预览 Apple Live 实况视频">◎ LIVE</span>`);
      }
      if (p.format_group === "raw") {
        badges.push(`<span class="badge-pill badge-raw">${escapeHtml(p.file_ext.toUpperCase())}</span>`);
      } else if (p.format_group === "heic") {
        badges.push(`<span class="badge-pill">HEIC</span>`);
      }

      const catText = formatTileTagsText(p);
      const faceBadge = p.face_count > 0 ? `<span class="tile-faces">👤 ${p.face_count}</span>` : "";

      tile.innerHTML = `
        <div class="tile-check" data-check="${escapeHtml(p.id)}">${state.selectedIds.has(p.id) ? "✓" : ""}</div>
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

      tile.addEventListener("click", (e) => {
        if (state.selectedIds.size > 0 || e.shiftKey || e.ctrlKey || e.metaKey) {
          handlePhotoSelectClick(p, e.shiftKey);
        } else {
          openLightbox(p._index);
        }
      });

      // Apple Live Photo hover video preview right inside the grid!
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

  // ==================== 多选、Shift 连选与拖拽框选 (String photo_id!) ====================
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
    el.viewport.classList.toggle("selection-mode", state.selectedIds.size > 0);
    el.canvas.querySelectorAll(".photo-tile").forEach((tile) => {
      const pid = String(tile.dataset.id);
      const sel = state.selectedIds.has(pid);
      tile.classList.toggle("selected", sel);
      const chk = tile.querySelector(".tile-check");
      if (chk) chk.textContent = sel ? "✓" : "";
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
      el.btnSelectAll.textContent = "全选当前视图";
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
    el.btnSelectAll.textContent =
      count === state.photos.length ? "取消全选" : `全选当前 (${state.photos.length})`;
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

  // ==================== 全屏高清查看器 (Lightbox) & 多标签正/负向锁定面板 ====================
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

    if (p.is_live && p.has_live_video) {
      el.lbLiveBtn.classList.remove("hidden");
    } else {
      el.lbLiveBtn.classList.add("hidden");
    }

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
        p.category = p.tag_names[0] || "未命中分类";
      }
      if (targetState === "active") toast(`已添加并锁定「${tag}」`);
      else if (targetState === "rejected") toast(`已永久排除误标「${tag}」（重算与换模型均不再复发）`);
      else toast(`已解除「${tag}」的人工锁定，恢复自动判定`);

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

    // 1. Active Multi-Label Tags
    if (!activeTags.length) {
      el.lbTags.innerHTML = `<span class="empty-mini">当前无生效分类标签</span>`;
    } else {
      el.lbTags.innerHTML = activeTags
        .map((t) => {
          const isLocked = Boolean(t.is_user_override);
          const confPct = Math.round((t.confidence || 0) * 100);
          return `
            <span class="insp-tag-pill ${isLocked ? "user-locked" : ""}">
              <span class="tag-click" data-jump-tag="${escapeHtml(t.tag)}" title="点击查看全部「${escapeHtml(t.tag)}」">
                ${isLocked ? "🔒" : catIcon(t.tag)} ${escapeHtml(t.tag)}
              </span>
              <span class="tag-conf">${isLocked ? "人工锁定" : `${confPct}%`}</span>
              <button class="tag-reject-btn" data-reject-tag="${escapeHtml(t.tag)}" title="永久剔除此标签 (state=rejected)">✕</button>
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
          patchSinglePhotoTag(p.id, btn.dataset.rejectTag, "rejected", "studio_ui_reject_false_positive");
        });
      });
    }

    // 2. Rejected Negative-Locked Tags
    if (!rejectedTags.length) {
      el.lbRejectedBlock.classList.add("hidden");
    } else {
      el.lbRejectedBlock.classList.remove("hidden");
      el.lbRejectedTags.innerHTML = rejectedTags
        .map(
          (t) => `
            <span class="insp-rejected-pill">
              <span>🚫 ${escapeHtml(t.tag)}</span>
              <button data-unlock-tag="${escapeHtml(t.tag)}" title="解除负向锁定，恢复 AI 自动判定">↩ 恢复</button>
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

    // 3. AI Gate-2 & Fusion Evidence Summary
    const evLines = [];
    for (const t of activeTags) {
      const ev = t.evidence;
      if (!ev) continue;
      const parts = [];
      if (ev.verified_human_faces !== undefined) parts.push(`验证真人脸 ${ev.verified_human_faces} 张`);
      if (ev.foreground_group_people !== undefined) parts.push(`前景合照 ${ev.foreground_group_people} 人`);
      if (ev.trip_id) parts.push(`行程 ${ev.trip_id}`);
      if (ev.ocr_boxes !== undefined && ev.ocr_boxes > 0) parts.push(`文本行 ${ev.ocr_boxes}`);
      if (ev.margin !== undefined) parts.push(`对比度裕度 +${ev.margin}`);
      if (ev.ui_visual_margin !== undefined) parts.push(`UI裕度 ${ev.ui_visual_margin}`);
      if (ev.rejected_candidates && ev.rejected_candidates.length) {
        const rejStr = ev.rejected_candidates.map((r) => r.winning_group).join(", ");
        parts.push(`门禁2已拦截非人干扰: ${rejStr}`);
      }
      if (ev.suppressed_tags && ev.suppressed_tags.length) {
        const supStr = ev.suppressed_tags.map((s) => s.tag).join("/");
        parts.push(`跨类抑制: ${supStr}`);
      }
      if (ev.reason) parts.push(`备注: ${ev.reason}`);
      evLines.push(
        `<div class="evidence-line"><b>[${escapeHtml(t.tag)}]</b> 来源: <code>${escapeHtml(t.source)}</code>${
          parts.length ? " · " + escapeHtml(parts.join(" | ")) : ""
        }</div>`
      );
    }
    el.lbEvidence.innerHTML = evLines.length
      ? evLines.join("")
      : `<span class="empty-mini">当前照片无命中标签判据（已过滤假阳性）</span>`;

    // 4. Recognized Persons in this photo
    const faces = detail?.faces || (p.persons || []).map((pe) => ({
      id: pe.avatar_face_id,
      person_id: pe.id,
      person_name: pe.name,
    }));

    if (!faces.length) {
      el.lbPersons.innerHTML = `<span class="empty-mini">未检出需要聚类的人物正脸</span>`;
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

    // 5. EXIF, GPS, Trip & NAS File Paths
    const exif = detail?.exif || {};
    const width = detail?.width || p.width || 0;
    const height = detail?.height || p.height || 0;
    const gpsLat = detail?.gps_lat ?? p.gps_lat;
    const gpsLon = detail?.gps_lon ?? p.gps_lon;
    const tripId = detail?.trip_id || p.trip_id;
    const allPaths = detail?.files
      ? detail.files.filter((f) => !f.is_missing).map((f) => f.file_path)
      : p.file_paths || [p.file_path];

    const rows = [
      ["内容哈希 ID", `${p.id.slice(0, 16)}...`],
      ["拍摄时间", detail?.taken_at || p.taken_at || "—"],
      ["分辨率", width > 0 ? `${width} × ${height}` : "—"],
      ["文件大小", formatBytes(detail?.file_size || p.file_size)],
      ["相机品牌", exif.make || "—"],
      ["设备型号", exif.model || "—"],
      ["镜头", exif.lens || "—"],
      ["光圈 / 曝光", [exif.fnumber ? `f/${exif.fnumber}` : "", exif.exposure].filter(Boolean).join(" · ") || "—"],
      ["ISO", exif.iso ? `ISO ${exif.iso}` : "—"],
      ["GPS 坐标", gpsLat !== null && gpsLat !== undefined ? `${gpsLat}, ${gpsLon}` : "无 GPS"],
      ["旅游行程会话", tripId || "常驻地 / 非行程"],
      ["文件路径", allPaths.join("\n")],
    ];
    el.lbExifList.innerHTML = rows
      .map(([k, v]) => `<dt>${escapeHtml(k)}</dt><dd>${escapeHtml(String(v || "—"))}</dd>`)
      .join("");
  }

  // ==================== 本地 / NAS 文件夹可视化浏览弹窗 ====================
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
      el.fsImgHint.textContent = data.direct_images > 0 ? `当前目录含 ${data.direct_images}+ 张照片` : "";

      const shortcuts = data.shortcuts || [];
      el.fsShortcuts.innerHTML = shortcuts
        .map((s) => `<button class="facet-pill" data-path="${escapeHtml(s.path)}">📁 ${escapeHtml(s.label)}</button>`)
        .join("");
      el.fsShortcuts.querySelectorAll(".facet-pill").forEach((b) => {
        b.addEventListener("click", () => browseDirectory(b.dataset.path));
      });

      if (!data.dirs || !data.dirs.length) {
        el.fsDirList.innerHTML = `<div class="empty-mini">此目录下没有子文件夹，可直接点击上方「导入并扫描」</div>`;
      } else {
        el.fsDirList.innerHTML = data.dirs
          .map(
            (d) => `
            <div class="fs-dir-item" data-path="${escapeHtml(d.path)}">
              <span>📁 ${escapeHtml(d.name)}</span>
              <span class="date-count">${d.image_hint_count > 0 ? `${d.image_hint_count}+ 张图片` : ""}</span>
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

  // ==================== SSE 实时后台进度与标签推送流 ====================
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
          toast(`后台任务异常: ${msg.error || "未知错误"}`);
        }
      } catch (_) {}
    };
  }

  // ==================== 事件绑定 ====================
  function bindEvents() {
    // 左侧总览视图切换
    document.querySelectorAll(".nav-section > .nav-item").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.navMode = btn.dataset.nav;
        state.selectedTags = [];
        state.activeFolderId = 0;
        state.selectedPersonIds = [];
        state.activeTripId = "";
        clearSelection();
        renderSidebar();
        renderFacets();
        loadPhotos();
      });
    });

    // 多标签组合筛选 & 交集/并集切换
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

    // 多人同框切换
    $("#btn-toggle-multi-person").addEventListener("click", () => {
      state.multiPersonMode = !state.multiPersonMode;
      renderSidebar();
    });

    // 人物合并弹窗
    $("#btn-merge-persons").addEventListener("click", () => {
      if (state.persons.length < 2) {
        toast("至少需要 2 个人物聚类才能执行合并");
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
        toast("请至少勾选 2 个属于同一人的人物头像");
        return;
      }
      const [targetId, ...sourceIds] = state.mergeSelectedIds;
      try {
        await api("/api/v1/studio/persons/merge", {
          method: "POST",
          body: { target_id: targetId, source_ids: sourceIds },
        });
        el.mergeModal.classList.add("hidden");
        toast("人物合并成功");
        state.selectedPersonIds = [];
        await refreshBootstrap();
        await loadPhotos(false);
      } catch (err) {
        toast(err.message);
      }
    });

    // 搜索模式切换 (关键词 vs SigLIP 2 语义搜图)
    el.btnModeKeyword.addEventListener("click", () => setSearchMode("keyword"));
    el.btnModeSemantic.addEventListener("click", () => setSearchMode("semantic"));

    let searchTimer = null;
    el.searchInput.addEventListener("input", () => {
      state.searchQ = el.searchInput.value;
      el.btnClearSearch.classList.toggle("hidden", !state.searchQ);
      clearTimeout(searchTimer);
      const delay = state.searchMode === "semantic" ? 380 : 180;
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

    // 高级多维筛选开关与字段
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

    // 排序与网格无级缩放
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

    // 全选 / 批量多标签正负向锁定 / 安全回收站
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
          body: { photo_ids: ids, tag, state: "active", note: "studio_batch_active_lock" },
        });
        toast(`已为 ${ids.length} 张照片添加并锁定「${tag}」标签`);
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
          body: { photo_ids: ids, tag, state: "rejected", note: "studio_batch_reject_lock" },
        });
        toast(`已为 ${ids.length} 张照片永久排除误标「${tag}」`);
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
        toast(`已提交 ${ids.length} 张照片后台重新推理（人工锁定标签自动保留）`);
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
        toast(`已将 ${res.trashed} 张照片移入安全回收站（NAS 原图零修改）`);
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
        toast(`已还原 ${res.restored} 张照片至图库`);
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
      if (!window.confirm(`确定从图库索引中移除这 ${ids.length} 张照片记录吗？（NAS 磁盘原文件保持安全不删除）`)) {
        return;
      }
      try {
        const res = await api("/api/v1/studio/photos/remove", {
          method: "POST",
          body: { photo_ids: ids, delete_disk: false },
        });
        toast(`已从图库移除 ${res.removed_from_db} 条记录`);
        clearSelection();
        await refreshBootstrap();
        await loadPhotos(false);
      } catch (err) {
        toast(err.message);
      }
    });

    el.btnEmptyTrash.addEventListener("click", async () => {
      if (!state.photos.length) return;
      if (!window.confirm(`确定清空回收站中的全部 ${state.photos.length} 条记录吗？（不会删除磁盘原图）`)) return;
      const ids = state.photos.map((p) => p.id);
      try {
        await api("/api/v1/studio/photos/remove", {
          method: "POST",
          body: { photo_ids: ids, delete_disk: false },
        });
        toast("回收站记录已清空");
        clearSelection();
        await refreshBootstrap();
        await loadPhotos();
      } catch (err) {
        toast(err.message);
      }
    });

    // 顶栏 0-GPU 秒级重融合 & 运维模型热切换弹窗
    const triggerInstantRefuse = async () => {
      toast("正在重读 taxonomy.yaml 并执行 0-GPU 秒级重融合...");
      try {
        const res = await api("/api/v1/admin/refuse", { method: "POST" });
        toast(`秒级重融合完成：共更新 ${res.refused_photos} 张照片，耗时 ${res.elapsed_sec}s`);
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
      $("#btn-reanalyze-current-folder").classList.toggle("hidden", state.navMode !== "folder" || !state.activeFolderId);
      el.reanalyzeModal.classList.remove("hidden");
    });

    $("#btn-close-reanalyze-modal").addEventListener("click", () => el.reanalyzeModal.classList.add("hidden"));

    $("#btn-reanalyze-current-folder").addEventListener("click", async () => {
      if (!state.activeFolderId) return;
      el.reanalyzeModal.classList.add("hidden");
      try {
        await api(`/api/v1/studio/folders/${state.activeFolderId}/scan`, { method: "POST" });
        toast("已启动当前文件夹增量扫描任务");
        await refreshBootstrap();
      } catch (err) {
        toast(err.message);
      }
    });

    $("#btn-reanalyze-all").addEventListener("click", async () => {
      if (!window.confirm("确定对全库照片重新执行 GPU 特征提取与三道门禁融合吗？（人工锁定的正负标签不会丢失）")) return;
      el.reanalyzeModal.classList.add("hidden");
      try {
        await api("/api/v1/studio/reanalyze", {
          method: "POST",
          body: { all: true, run_async: true },
        });
        toast("已启动全库后台重新推理任务");
        await refreshBootstrap();
      } catch (err) {
        toast(err.message);
      }
    });

    $("#btn-trigger-reindex").addEventListener("click", async () => {
      const targetModel = el.reindexModelSelect.value;
      if (!targetModel) return;
      el.reanalyzeModal.classList.add("hidden");
      toast(`已启动「${targetModel}」后台影子重索引（免读 NAS 原盘，复用已有人脸/OCR 框）...`);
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

    // 文件夹添加弹窗
    $("#btn-open-add-folder").addEventListener("click", openFolderModal);
    $("#btn-empty-add-folder").addEventListener("click", openFolderModal);
    $("#btn-close-folder-modal").addEventListener("click", () => el.folderModal.classList.add("hidden"));
    $("#btn-fs-up").addEventListener("click", () => {
      if (state.fsParentPath) browseDirectory(state.fsParentPath);
    });

    $("#btn-confirm-add-folder").addEventListener("click", async () => {
      const p = el.folderPathInput.value.trim();
      if (!p) {
        toast("请输入或选择文件夹路径");
        return;
      }
      const btn = $("#btn-confirm-add-folder");
      btn.disabled = true;
      btn.textContent = "正在提交...";
      try {
        await api("/api/v1/studio/folders", {
          method: "POST",
          body: { path: p, run_async: true },
        });
        el.folderModal.classList.add("hidden");
        toast("目录已挂载，正在执行 Pass 1 去重与 Pass 2 GPU 推理...", 4000);
        await refreshBootstrap();
        await loadPhotos();
      } catch (err) {
        toast(err.message);
      } finally {
        btn.disabled = false;
        btn.textContent = "导入并扫描";
      }
    });

    // Lightbox 交互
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
        toast("已提交单张照片重新推理");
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
          toast("已从图库移除记录");
        } else {
          await api("/api/v1/studio/photos/trash", {
            method: "POST",
            body: { photo_ids: [p.id] },
          });
          toast("已移入安全回收站");
        }
        const nextIdx = state.lightboxIndex;
        await refreshBootstrap();
        await loadPhotos(false);
        if (state.photos.length === 0) {
          closeLightbox();
        } else {
          openLightbox(Math.min(nextIdx, state.photos.length - 1));
        }
      } catch (err) {
        toast(err.message);
      }
    });

    // 主题切换
    $("#btn-toggle-theme").addEventListener("click", () => {
      const html = document.documentElement;
      const next = html.getAttribute("data-theme") === "dark" ? "light" : "dark";
      html.setAttribute("data-theme", next);
      $("#theme-icon").textContent = next === "dark" ? "🌙" : "☀️";
    });

    // 全局键盘快捷键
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
