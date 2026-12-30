(() => {
  "use strict";

  const Icons = window.StudioIcons;
  const CHECK_SVG = Icons.svg("check", 13);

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
    vlm: null,
    personalProbe: null,

    // Navigation & multi-tag filter state
    navMode: "all", // all | map | live | heic | raw | untagged | trash | category | folder | person | location | unlocated | map_cluster
    cameFromMap: false,
    mapData: null,
    mapInstance: null,
    activeMapCluster: null,
    mapPinUnlocatedItems: [],
    mapPinSelectedIds: new Set(),
    mapPinPickMode: false,
    selectedTags: [],
    multiTagMode: false,
    tagMatchMode: "all", // all (AND) | any (OR)
    activeFolderId: 0,
    activeLocationId: 0,
    selectedPersonIds: [],
    multiPersonMode: false,
    personsExpanded: false,
    activeTripId: "",

    // Duplicate detection & 3-mode cleanup state
    dupMode: "strict", // strict | exact | burst
    dupReport: null,
    dupKeepChoices: new Map(), // group_id -> item_key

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
    lastLayoutWidth: 0,
    tileLayoutMap: new Map(), // photoId -> { top, left, size, index }
    mountedRows: new Map(),   // rowIndex -> DOM element

    // Lightbox state
    lightboxOpen: false,
    lightboxIndex: -1,
    lightboxZoom: 1,
    lightboxPanX: 0,
    lightboxPanY: 0,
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
    personsGrid: $("#persons-grid"),
    personHintBar: $("#person-hint-bar"),
    btnTogglePersonsExpand: $("#btn-toggle-persons-expand"),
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
    vlmCapsuleBtn: $("#btn-vlm-capsule"),
    vlmCapsuleDot: $("#vlm-capsule-dot"),
    vlmCapsuleText: $("#vlm-capsule-text"),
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
    btnBackToMap: $("#btn-back-to-map"),
    btnVlmRescueUntagged: $("#btn-vlm-rescue-untagged"),
    btnMapOpenPinner: $("#btn-map-open-pinner"),
    btnMapMergeLocs: $("#btn-map-merge-locs"),
    btnSelectAll: $("#btn-select-all"),
    btnEmptyTrash: $("#btn-empty-trash"),
    mapViewport: $("#map-viewport"),
    mapCanvas: $("#photo-map-canvas"),
    mapMarkers: $("#photo-map-markers"),
    mapCityPills: $("#map-city-pills"),
    mapEmptyBanner: $("#map-empty-banner"),
    mapPhotoDrawer: $("#map-photo-drawer"),
    mapDrawerTitle: $("#map-drawer-title"),
    mapDrawerSub: $("#map-drawer-sub"),
    mapDrawerPhotos: $("#map-drawer-photos"),
    mapPinDrawer: $("#map-pin-drawer"),
    mapPinThumbs: $("#map-pin-thumbs"),
    mapPinSelCount: $("#map-pin-sel-count"),
    mapPinCityInput: $("#map-pin-city-input"),
    duplicatesViewport: $("#duplicates-viewport"),
    dupGroupsList: $("#dup-groups-list"),
    dupBatchActions: $("#dup-batch-actions"),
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
    lbStage: $("#lightbox-stage"),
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
  let vlmPollTimer = null;
  let activeEventSource = null;
  let activeHoverVideo = null;
  let activeHoverTimer = null;
  let activeHoverTileId = "";
  let scrollIdleTimer = null;
  let lbLoadToken = 0;
  const preloadedPreviews = new Set();
  const sidebarSigs = {
    categories: "",
    locations: "",
    persons: "",
    folders: "",
  };

  function clearActiveHoverVideo() {
    if (activeHoverTimer) {
      clearTimeout(activeHoverTimer);
      activeHoverTimer = null;
    }
    if (activeHoverVideo) {
      activeHoverVideo.pause();
      activeHoverVideo.removeAttribute("src");
      activeHoverVideo.load();
      activeHoverVideo.remove();
      activeHoverVideo = null;
    }
    activeHoverTileId = "";
  }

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
    if (options.body && typeof options.body === "object" && !(options.body instanceof FormData)) {
      options.headers = { "Content-Type": "application/json", ...(options.headers || {}) };
      options.body = JSON.stringify(options.body);
    }
    const resp = await fetch(url, options);
    const data = await resp.json().catch(() => ({ ok: false, detail: `HTTP ${resp.status}` }));
    if (resp.status === 401 && !String(url).startsWith("/api/v1/auth/")) {
      window.StudioAuth?.handleSessionExpired();
    }
    if (!resp.ok || data.ok === false) {
      throw new Error(data.detail || data.error || `请求失败 (${resp.status})`);
    }
    return data;
  }

  function disconnectSSE() {
    if (activeEventSource) {
      try {
        activeEventSource.close();
      } catch (_) {}
      activeEventSource = null;
    }
  }

  function resetWorkspaceStateOnLogout() {
    disconnectSSE();
    clearActiveHoverVideo();
    if (jobPollTimer) {
      clearInterval(jobPollTimer);
      jobPollTimer = null;
    }
    if (vlmPollTimer) {
      clearInterval(vlmPollTimer);
      vlmPollTimer = null;
    }
    state.photos = [];
    state.photoMap.clear();
    state.selectedIds.clear();
    state.folders = [];
    state.locations = [];
    state.persons = [];
    state.stats = null;
    state.facets = null;
    state.activeJob = null;
    state.fsCurrentPath = "";
    state.fsParentPath = "";
    state.navMode = "all";
    state.selectedTags = [];
    state.selectedPersonIds = [];
    state.activeFolderId = 0;
    state.activeLocationId = 0;
    state.mountedRows.clear();
    state.virtualRows = [];
    if (el.canvas) el.canvas.innerHTML = "";
    if (el.lightbox && !el.lightbox.classList.contains("hidden")) {
      el.lightbox.classList.add("hidden");
      state.lightboxOpen = false;
    }
    sidebarSigs.categories = "";
    sidebarSigs.locations = "";
    sidebarSigs.persons = "";
    sidebarSigs.folders = "";
  }

  // ==================== 初始化 ====================
  async function init() {
    Icons.hydrate();
    bindEvents();
    if (window.StudioAuth) {
      await window.StudioAuth.init({
        api,
        toast,
        escapeHtml,
        formatBytes,
        onSessionReady: async () => {
          await Promise.all([loadPhotos(), refreshBootstrap()]);
          disconnectSSE();
          setTimeout(connectSSE, 180);
        },
        onSessionEnded: () => {
          resetWorkspaceStateOnLogout();
        },
        onLibraryMutated: async (switchToFolderId = 0) => {
          if (switchToFolderId > 0) {
            state.navMode = "folder";
            state.activeFolderId = Number(switchToFolderId);
            state.selectedTags = [];
            state.selectedPersonIds = [];
            state.activeLocationId = 0;
          }
          await refreshBootstrap();
          await loadPhotos();
        },
      });
      return;
    }
    await Promise.all([loadPhotos(), refreshBootstrap()]);
    setTimeout(connectSSE, 250);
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
      state.activeJob = mergeMonotonicJobState(data.latest_job);
      state.vlm = data.vlm || null;
      state.personalProbe = data.personal_probe || null;
      window.StudioAuth?.syncBootstrap(data);
      populateDynamicSelects();
      renderSidebar();
      renderFacets();
      renderEngineAndJobStatus();
      renderVlmAndProbeStatus();
      ensureJobPollingIfRunning();
      ensureVlmStatusPolling();
    } catch (err) {
      toast(`初始化失败: ${err.message}`);
    }
  }

  function mergeMonotonicJobState(incoming) {
    if (!incoming) return null;
    const prev = state.activeJob;
    if (prev && prev.job_id && prev.job_id === incoming.job_id && incoming.status === "running") {
      const mergedTotal = Math.max(Number(prev.total_items || 0), Number(incoming.total_items || 0));
      let mergedCur = Math.max(Number(prev.processed_items || 0), Number(incoming.processed_items || 0));
      if (mergedTotal > 0) mergedCur = Math.min(mergedTotal, mergedCur);
      return {
        ...prev,
        ...incoming,
        job_type: prev.job_type === "discover" ? "discover" : (incoming.job_type || prev.job_type || "scan"),
        processed_items: mergedCur,
        total_items: mergedTotal,
      };
    }
    return incoming;
  }

  function ensureJobPollingIfRunning() {
    if (state.activeJob && state.activeJob.status === "running") {
      if (!jobPollTimer) {
        const jid = state.activeJob.job_id;
        jobPollTimer = setInterval(async () => {
          try {
            const job = await api(`/api/v1/jobs/${jid}`);
            state.activeJob = mergeMonotonicJobState(job);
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
    const countMapEl = $("#count-map");
    if (countMapEl) {
      countMapEl.textContent = Math.max(0, (st.total_photos || 0) - (st.unlocated_count || 0));
    }
    $("#count-live").textContent = st.live_count;
    $("#count-heic").textContent = st.heic_count;
    $("#count-raw").textContent = st.raw_count;
    $("#count-untagged").textContent = st.untagged_count || 0;
    const countDupEl = $("#count-duplicates");
    if (countDupEl) {
      countDupEl.textContent = state.dupReport ? state.dupReport.total_groups : (st.exact_duplicate_groups || 0);
    }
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

    // 智能分类列表 (现代矢量图标 + 精简短标签，仅数据变化时重建 DOM)
    const catSig = JSON.stringify({
      m: state.navMode === "category" ? state.selectedTags : null,
      c: state.categories.map((n) => [n, (st.categories && st.categories[n]) || 0]),
    });
    if (catSig !== sidebarSigs.categories) {
      sidebarSigs.categories = catSig;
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
          state.cameFromMap = false;
          clearSelection();
          renderSidebar();
          renderFacets();
          loadPhotos();
        });
      });
    }

    // 人物头像墙：优先展示已编辑姓名的人物，未编辑人名的按照片数降序排列；数量多时默认折叠为 6 项
    const PERSONS_COLLAPSED_LIMIT = 6;
    const isPersonNamed = (p) => Boolean(p.is_user_named || (p.name && !/^人物\s*\d+$/.test(String(p.name).trim())));
    const sortedPersons = [...state.persons].sort((a, b) => {
      const na = isPersonNamed(a) ? 1 : 0;
      const nb = isPersonNamed(b) ? 1 : 0;
      if (na !== nb) return nb - na;
      if ((b.photo_count || 0) !== (a.photo_count || 0)) return (b.photo_count || 0) - (a.photo_count || 0);
      return (a.id || 0) - (b.id || 0);
    });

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

    let visiblePersons = sortedPersons;
    if (!state.personsExpanded && sortedPersons.length > PERSONS_COLLAPSED_LIMIT) {
      const head = sortedPersons.slice(0, PERSONS_COLLAPSED_LIMIT);
      const headIds = new Set(head.map((x) => x.id));
      const extraSelected = sortedPersons.filter(
        (x) => state.selectedPersonIds.includes(x.id) && !headIds.has(x.id)
      );
      visiblePersons = [...head, ...extraSelected];
    }

    if (el.btnTogglePersonsExpand) {
      if (sortedPersons.length <= PERSONS_COLLAPSED_LIMIT) {
        el.btnTogglePersonsExpand.classList.add("hidden");
      } else {
        el.btnTogglePersonsExpand.classList.remove("hidden");
        const hiddenCnt = Math.max(0, sortedPersons.length - visiblePersons.length);
        el.btnTogglePersonsExpand.innerHTML = state.personsExpanded
          ? `<span>收起人物列表</span>${Icons.svg("chevronUp", 13)}`
          : `<span>展开其余 ${hiddenCnt} 位人物</span>${Icons.svg("chevronDown", 13)}`;
      }
    }

    const personSig = JSON.stringify({
      a: state.selectedPersonIds,
      exp: state.personsExpanded,
      p: visiblePersons.map((x) => [x.id, x.name, isPersonNamed(x), x.avatar_face_id, x.photo_count]),
    });
    if (personSig !== sidebarSigs.persons) {
      sidebarSigs.persons = personSig;
      if (!visiblePersons.length) {
        el.personsGrid.innerHTML = `<div class="empty-mini">尚无人物聚类</div>`;
      } else {
        el.personsGrid.innerHTML = visiblePersons
          .map((p) => {
            const active = state.selectedPersonIds.includes(p.id);
            const namedCls = isPersonNamed(p) ? "is-named" : "";
            const avSrc = p.avatar_url || (p.avatar_face_id ? `/api/v1/faces/${p.avatar_face_id}/avatar` : "");
            return `
              <div class="person-card ${namedCls} ${active ? "active" : ""}" data-pid="${p.id}">
                <button class="person-edit-btn" data-rename="${p.id}" data-name="${escapeHtml(p.name)}" title="编辑人物姓名">
                  ${Icons.svg("edit", 10)}
                </button>
                <div class="person-avatar-wrap">
                  ${avSrc ? `<img src="${avSrc}" loading="lazy" decoding="async" fetchpriority="low" alt="${escapeHtml(p.name)}" />` : ""}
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
    }

    // 存储源目录
    const runningTarget =
      state.activeJob && state.activeJob.status === "running"
        ? String(state.activeJob.target_path || "").replace(/\/+$/, "")
        : "";
    const folderSig = JSON.stringify({
      a: state.navMode === "folder" ? state.activeFolderId : 0,
      rt: runningTarget,
      js: state.activeJob?.status || "",
      f: state.folders.map((x) => [x.id, x.name, x.path, x.analyzed_count, x.photo_count, x.unscanned_count || 0]),
    });
    if (folderSig !== sidebarSigs.folders) {
      sidebarSigs.folders = folderSig;
      if (!state.folders.length) {
        el.foldersList.innerHTML = `<div class="empty-mini">点击「+ 导入」添加目录</div>`;
      } else {
        el.foldersList.innerHTML = state.folders
          .map((f) => {
            const active = state.navMode === "folder" && state.activeFolderId === f.id;
            const unscannedCnt = Number(f.unscanned_count || Math.max(0, (f.photo_count || 0) - (f.analyzed_count || 0)));
            const fNorm = String(f.path || "").replace(/\/+$/, "");
            const isScanningThis =
              Boolean(state.activeJob && state.activeJob.status === "running") &&
              Boolean(runningTarget && (runningTarget === fNorm || runningTarget.startsWith(fNorm + "/") || fNorm.startsWith(runningTarget + "/")));
            const subText =
              unscannedCnt > 0 && f.analyzed_count === 0
                ? `待扫描 ${unscannedCnt} 张 · ${escapeHtml(f.path)}`
                : `${f.analyzed_count}/${f.photo_count} 张已识别 · ${escapeHtml(f.path)}`;
            const alwaysVis = unscannedCnt > 0 || isScanningThis ? "always-vis" : "";
            const primaryActionBtn = isScanningThis
              ? `<button class="folder-stop-pill" data-stop-scan="${f.id}" title="立即停止该目录的扫描识别">${Icons.svg("stop", 10)}<span>停止</span></button>`
              : unscannedCnt > 0
                ? `<button class="folder-scan-pill" data-scan="${f.id}" title="开始扫描识别该目录 (${unscannedCnt} 张待识别)">${Icons.svg("play", 10)}<span>扫描</span></button>`
                : `<button class="mini-icon-btn" data-scan="${f.id}" title="增量扫描新照片">${Icons.svg("refresh", 12)}</button>`;

            return `
              <div class="folder-row ${active ? "active" : ""}" data-fid="${f.id}">
                <span class="folder-icon-wrap">${Icons.svg("folder", 15)}</span>
                <div class="folder-meta">
                  <div class="folder-name" title="${escapeHtml(f.path)}">${escapeHtml(f.name)}</div>
                  <div class="folder-sub">${subText}</div>
                </div>
                <div class="folder-actions ${alwaysVis}">
                  ${primaryActionBtn}
                  <button class="mini-icon-btn" data-rm="${f.id}" data-fname="${escapeHtml(f.name)}" title="移除目录记录并停止扫描">${Icons.svg("close", 12)}</button>
                </div>
              </div>
            `;
          })
          .join("");

        el.foldersList.querySelectorAll(".folder-row").forEach((row) => {
          row.addEventListener("click", (e) => {
            if (e.target.closest("button")) return;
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
            toast("已启动目录扫描与智能分类…");
            try {
              const res = await api(`/api/v1/studio/folders/${fid}/scan`, { method: "POST" });
              state.activeJob = {
                job_id: res.job_id,
                job_type: "scan",
                status: "running",
                target_path: res.target_path || "",
                processed_items: 0,
                total_items: 0,
              };
              renderEngineAndJobStatus();
              await refreshBootstrap();
            } catch (err) {
              toast(err.message);
            }
          });
        });

        el.foldersList.querySelectorAll("[data-stop-scan]").forEach((btn) => {
          btn.addEventListener("click", async (e) => {
            e.stopPropagation();
            await cancelActiveRunningJob();
          });
        });

        el.foldersList.querySelectorAll("[data-rm]").forEach((btn) => {
          btn.addEventListener("click", async (e) => {
            e.stopPropagation();
            const fid = Number(btn.dataset.rm);
            const fname = btn.dataset.fname || "此目录";
            if (
              !window.confirm(
                `确认从图库移除目录「${fname}」？\n\n• 若该目录正在扫描识别，将立即终止后台扫描\n• 该目录下的照片将不再显示在图库中（不会删除磁盘上的原始文件）`
              )
            ) {
              return;
            }
            try {
              const res = await api(`/api/v1/studio/folders/${fid}`, { method: "DELETE" });
              if (res.cancelled_jobs && res.cancelled_jobs.length > 0) {
                state.activeJob = null;
                if (jobPollTimer) {
                  clearInterval(jobPollTimer);
                  jobPollTimer = null;
                }
              }
              if (state.activeFolderId === fid) {
                state.navMode = "all";
                state.activeFolderId = 0;
              }
              toast(`已移除目录「${fname}」（磁盘原文件未改动）`);
              await refreshBootstrap();
              await loadPhotos();
            } catch (err) {
              toast(err.message);
            }
          });
        });
      }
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

  async function cancelActiveRunningJob() {
    try {
      const jid = state.activeJob?.job_id || null;
      await api("/api/v1/studio/jobs/cancel", {
        method: "POST",
        body: { job_id: jid },
      });
      state.activeJob = null;
      if (jobPollTimer) {
        clearInterval(jobPollTimer);
        jobPollTimer = null;
      }
      renderEngineAndJobStatus();
      renderSidebar();
      updateViewHeader();
      toast("已停止后台扫描识别任务");
      await refreshBootstrap();
      await loadPhotos(false);
    } catch (err) {
      toast(err.message);
    }
  }

  function renderEngineAndJobStatus() {
    const rt = state.health?.models_runtime || {};
    const mem = state.health?.unified_memory || {};
    const hw = state.health?.hardware_accel || {};
    const cpuInfo = hw.cpu_threads || {};
    const activeEmb = rt.active_models?.embedding || "siglip2_base_fp16";
    const memShort =
      mem.MemAvailable && mem.MemTotal ? `${mem.MemAvailable} / ${mem.MemTotal} GiB` : "就绪";

    const hwParts = [];
    if (hw.nvjpg_vic_active) hwParts.push(`NVJPG×${hw.nvjpg_engines || 2}+VIC`);
    if (hw.cuda_preprocess_active) hwParts.push("CUDA裁剪");
    const hwTag = hwParts.length ? hwParts.join("+") : "多核SIMD";
    const threadTag = cpuInfo.total_cores
      ? `${cpuInfo.decode_workers || 1}线程并发 · 保留${cpuInfo.reserved_system_cores || 0}核`
      : "";

    const metricModelEl = $("#metric-active-model");
    const metricMemEl = $("#metric-memory");
    const metricHwEl = $("#metric-hw-accel");
    if (metricModelEl) metricModelEl.textContent = activeEmb;
    if (metricMemEl) metricMemEl.textContent = memShort;
    if (metricHwEl) metricHwEl.textContent = threadTag ? `${hwTag} (${threadTag})` : hwTag;

    const cancelJobBtn = $("#btn-cancel-active-job");
    const job = state.activeJob;
    if (job && job.status === "running") {
      cancelJobBtn?.classList.remove("hidden");
      el.modelDot.className = "status-dot loading";
      const tot = Number(job.total_items || 0);
      const rawCur = Number(job.processed_items || 0);
      const isDiscover = job.job_type === "discover" || String(job.job_id || "").startsWith("discover_");
      if (isDiscover) {
        el.modelStatusText.textContent = "载入目录中…";
        el.queueStatusText.textContent = rawCur > 0 ? `已载入 ${rawCur} 张` : "正在读取照片列表";
        el.aiProgressTrack.classList.remove("hidden");
        el.aiProgressFill.style.width = "24%";
      } else if (tot > 0) {
        const cur = Math.min(tot, Math.max(0, rawCur));
        const pct = Math.min(100, Math.round((cur / tot) * 100));
        el.modelStatusText.textContent = `总进度 ${pct}%`;
        el.queueStatusText.textContent = `已完成 ${cur} / ${tot} 张`;
        el.aiProgressTrack.classList.remove("hidden");
        el.aiProgressFill.style.width = `${Math.max(4, pct)}%`;
      } else {
        el.modelStatusText.textContent = "总进度 0%";
        el.queueStatusText.textContent = "正在统计照片总数…";
        el.aiProgressTrack.classList.remove("hidden");
        el.aiProgressFill.style.width = "6%";
      }
    } else {
      cancelJobBtn?.classList.add("hidden");
      el.modelDot.className = "status-dot ready";
      el.modelStatusText.textContent = "就绪";
      const totalIndexed = state.stats?.indexed_count || 0;
      const unscannedCnt = state.stats?.unscanned_count || 0;
      el.queueStatusText.textContent =
        unscannedCnt > 0
          ? `待处理 ${unscannedCnt} 张`
          : totalIndexed > 0
            ? `已整理 ${totalIndexed} 张`
            : "暂无待处理照片";
      el.aiProgressTrack.classList.add("hidden");
    }
  }

  // ==================== 快慢双系统 VLM 控制 & Immich 地图足迹引擎 ====================
  const QUICK_PIN_CITIES = [
    "上海", "北京", "广州", "深圳", "杭州", "成都", "重庆", "三亚",
    "西安", "厦门", "大理", "拉萨", "香港", "东京", "巴黎", "伦敦", "纽约", "悉尼",
  ];

  function renderVlmAndProbeStatus() {
    const vlm = state.vlm || { enabled: false, state: "off", auto_fallback_untagged: false };
    const mem = state.health?.unified_memory || {};
    const untaggedCnt = state.stats?.untagged_count || 0;

    if (el.vlmCapsuleBtn) {
      el.vlmCapsuleBtn.classList.toggle("is-active", Boolean(vlm.enabled));
      if (!vlm.enabled) {
        el.vlmCapsuleDot.className = "status-dot off";
        el.vlmCapsuleText.textContent = "双系统: 关";
      } else if (vlm.state === "loading") {
        el.vlmCapsuleDot.className = "status-dot loading";
        el.vlmCapsuleText.textContent = "VLM 加载中…";
      } else {
        el.vlmCapsuleDot.className = "status-dot ready";
        el.vlmCapsuleText.textContent = "双系统: 开";
      }
    }

    const badgeEl = $("#vlm-status-badge");
    const powerBtn = $("#btn-toggle-vlm-power");
    const epEl = $("#vlm-endpoint-text");
    const memEl = $("#vlm-mem-avail");
    const chkAuto = $("#chk-vlm-auto-untagged");
    const hintEl = $("#vlm-untagged-count-hint");
    const rescueSettingsBtn = $("#btn-settings-vlm-untagged");

    if (badgeEl && powerBtn) {
      if (!vlm.enabled) {
        badgeEl.className = "vlm-state-pill off";
        badgeEl.textContent = "已关闭 · 统一内存已释放";
        powerBtn.className = "tactile-btn btn-blue";
        powerBtn.textContent = "开启双系统";
      } else if (vlm.state === "loading") {
        badgeEl.className = "vlm-state-pill loading";
        badgeEl.textContent = "正在加载模型权重…";
        powerBtn.className = "danger-outline-btn";
        powerBtn.textContent = "关闭并释放内存";
      } else if (vlm.state === "ready") {
        badgeEl.className = "vlm-state-pill ready";
        badgeEl.textContent = "运行中 · 按需就绪";
        powerBtn.className = "danger-outline-btn";
        powerBtn.textContent = "关闭并释放内存";
      } else {
        badgeEl.className = "vlm-state-pill loading";
        badgeEl.textContent = "待命 (首次调用自动拉起)";
        powerBtn.className = "danger-outline-btn";
        powerBtn.textContent = "关闭并释放内存";
      }
    }
    if (epEl) epEl.textContent = `${vlm.model_name || "lfm3-omni-2b"} @ ${vlm.endpoint || "127.0.0.1:8080"}`;
    if (memEl) {
      memEl.textContent =
        mem.MemAvailable && mem.MemTotal ? `${mem.MemAvailable} / ${mem.MemTotal} GiB` : "就绪";
    }
    if (chkAuto) chkAuto.checked = Boolean(vlm.auto_fallback_untagged);
    if (hintEl) {
      hintEl.textContent =
        untaggedCnt > 0
          ? `当前共有 ${untaggedCnt} 张「未分类」照片可交由 VLM 慢系统二次识别。`
          : "当前图库已全部完成分类（0 张未分类）；您也可在网格中多选任意照片点击「VLM 精审」。";
    }
    if (rescueSettingsBtn) {
      rescueSettingsBtn.textContent = untaggedCnt > 0 ? `识别未分类 (${untaggedCnt})` : "识别未分类";
    }

    const probe = state.personalProbe || {};
    const probeBadge = $("#probe-status-badge");
    const probeDesc = $("#probe-status-desc");
    if (probeBadge && probeDesc) {
      const trainedCats = (probe.trained_categories || []).length;
      const totalSamples = probe.total_override_samples || 0;
      if (probe.available && trainedCats > 0) {
        probeBadge.className = "vlm-state-pill ready";
        probeBadge.textContent = `已激活 · ${trainedCats} 类偏好`;
        probeDesc.textContent = `已从您的 ${totalSamples} 条人工标注中自动学习个人视觉原型与分类边界（0 额外显存）。`;
      } else {
        probeBadge.className = "vlm-state-pill off";
        probeBadge.textContent = "待命 · 自动学习";
        probeDesc.textContent = "当您手动锁定或排除任意照片标签时，自动利用 1152 维特征在线训练个人分类校准头。";
      }
    }

    if (el.btnVlmRescueUntagged) {
      const showRescue =
        state.navMode !== "map" &&
        state.navMode !== "duplicates" &&
        state.navMode !== "trash" &&
        (state.navMode === "untagged" || (Boolean(vlm.enabled) && untaggedCnt > 0));
      el.btnVlmRescueUntagged.classList.toggle("hidden", !showRescue);
    }
  }

  function ensureVlmStatusPolling() {
    if (state.vlm?.enabled && state.vlm?.state === "loading") {
      if (!vlmPollTimer) {
        vlmPollTimer = setInterval(async () => {
          try {
            const res = await api("/api/v1/studio/vlm/status");
            state.vlm = res.vlm;
            if (state.health && res.unified_memory) {
              state.health.unified_memory = res.unified_memory;
            }
            renderEngineAndJobStatus();
            renderVlmAndProbeStatus();
            if (!state.vlm?.enabled || state.vlm?.state !== "loading") {
              clearInterval(vlmPollTimer);
              vlmPollTimer = null;
              if (state.vlm?.state === "ready") {
                toast("VLM 慢系统已加载就绪，可按需识别疑难或未分类照片");
              }
            }
          } catch (_) {
            clearInterval(vlmPollTimer);
            vlmPollTimer = null;
          }
        }, 2200);
      }
    } else if (vlmPollTimer) {
      clearInterval(vlmPollTimer);
      vlmPollTimer = null;
    }
  }

  function openVlmSettingsTab() {
    document.querySelectorAll("[data-settings-tab]").forEach((b) => {
      b.classList.toggle("active", b.dataset.settingsTab === "stab-vlm");
    });
    document.querySelectorAll(".settings-tab-pane").forEach((pane) => {
      pane.classList.toggle("active", pane.id === "stab-vlm");
    });
    el.reanalyzeModal.classList.remove("hidden");
  }

  async function toggleVlmDualSystem(targetEnabled, autoUntaggedOverride = null) {
    const autoFlag =
      autoUntaggedOverride !== null
        ? Boolean(autoUntaggedOverride)
        : Boolean($("#chk-vlm-auto-untagged")?.checked);
    try {
      toast(targetEnabled ? "正在开启快慢双系统并后台加载 VLM…" : "正在关闭 VLM 并释放统一内存…");
      const res = await api("/api/v1/studio/vlm/toggle", {
        method: "POST",
        body: { enabled: Boolean(targetEnabled), auto_fallback_untagged: autoFlag },
      });
      state.vlm = res.vlm;
      if (state.health && res.unified_memory) {
        state.health.unified_memory = res.unified_memory;
      }
      renderEngineAndJobStatus();
      renderVlmAndProbeStatus();
      ensureVlmStatusPolling();
      if (!targetEnabled) {
        const avail = res.unified_memory?.MemAvailable;
        toast(avail ? `VLM 已关闭并释放内存（当前可用 ${avail} GiB）` : "VLM 已关闭并释放内存");
      }
      return true;
    } catch (err) {
      toast(`双系统切换失败: ${err.message}`);
      return false;
    }
  }

  async function triggerSelectiveVlmAnalyze(scope, photoIds = []) {
    if (!state.vlm?.enabled) {
      const ok = window.confirm(
        "当前「快慢双系统 VLM」处于关闭状态（未占用内存）。\n是否现在开启并加载 VLM 对目标照片进行深度识别？（识别完成后您可随时关闭释放内存）"
      );
      if (!ok) return;
      const enabledOk = await toggleVlmDualSystem(true);
      if (!enabledOk) return;
    }

    if (scope === "untagged" && (state.stats?.untagged_count || 0) === 0 && state.navMode !== "untagged") {
      toast("当前没有「未分类」照片，您可在图库框选任意照片后点击「VLM 精审」");
      return;
    }

    try {
      const body = scope === "selected"
        ? { scope: "selected", photo_ids: photoIds, run_async: true }
        : { scope: "untagged", run_async: true };
      await api("/api/v1/studio/vlm/analyze", { method: "POST", body });
      toast(
        scope === "selected"
          ? `已提交 ${photoIds.length} 张照片至 VLM 慢系统识别…`
          : "已启动「未分类照片」VLM 慢系统深度识别…"
      );
      el.reanalyzeModal.classList.add("hidden");
      if (scope === "selected" && state.selectedIds.size > 0) clearSelection();
      await refreshBootstrap();
    } catch (err) {
      toast(err.message);
    }
  }

  async function loadAndRenderMap(autoFit = false) {
    try {
      const data = await api("/api/v1/studio/map/points");
      state.mapData = data;
      state.locations = data.locations || state.locations;

      if (!state.mapInstance && window.StudioPhotoMap) {
        state.mapInstance = new window.StudioPhotoMap({
          container: el.mapViewport,
          canvas: el.mapCanvas,
          markersLayer: el.mapMarkers,
          onSelectCluster: (cluster) => openMapClusterDrawer(cluster),
          onPickCoordinate: (lat, lon) => {
            applyMapPinLocation({ locationName: "", lat, lon });
          },
          onStyleChange: (styleKey) => {
            document.querySelectorAll("[data-map-style]").forEach((btn) => {
              btn.classList.toggle("active", btn.dataset.mapStyle === styleKey);
            });
          },
        });
      }

      updateViewHeader();
      renderMapCityPills();

      const pts = data.points || [];
      const unlocatedCnt = data.unlocated_count || 0;
      if (el.mapEmptyBanner) {
        el.mapEmptyBanner.classList.toggle("hidden", pts.length > 0 || unlocatedCnt === 0);
        const sub = $("#map-empty-banner-sub");
        if (sub && unlocatedCnt > 0) {
          sub.textContent = `图库共有 ${unlocatedCnt} 张未定位照片 · 点击右侧按钮选择照片，点选热门城市或直接单击地图任意位置即可生成足迹气泡。`;
        }
      }

      if (state.mapInstance) {
        state.mapInstance.setPoints(pts, autoFit || pts.length > 0);
      }
    } catch (err) {
      toast(`加载地图足迹失败: ${err.message}`);
    }
  }

  function renderMapCityPills() {
    if (!el.mapCityPills) return;
    const locs = (state.mapData?.locations || state.locations || []).filter(
      (l) => l.center_lat !== null && l.center_lat !== undefined && l.center_lon !== null && l.center_lon !== undefined
    );
    if (!locs.length) {
      el.mapCityPills.innerHTML = "";
      return;
    }
    el.mapCityPills.innerHTML = locs
      .slice(0, 12)
      .map(
        (loc) => `
          <button type="button" class="map-city-chip" data-fly-lid="${loc.id}">
            ${Icons.svg(loc.is_home ? "home" : "mapPin", 11)}
            <span>${escapeHtml(loc.name)}</span>
            <b>${loc.photo_count}</b>
          </button>
        `
      )
      .join("");

    el.mapCityPills.querySelectorAll("[data-fly-lid]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const lid = Number(btn.dataset.flyLid);
        const loc = locs.find((x) => x.id === lid);
        if (!loc || !state.mapInstance) return;
        state.mapInstance.flyTo(loc.center_lat, loc.center_lon, 10.5, true);
        const items = (state.mapData?.points || []).filter((pt) => pt.location_id === lid);
        if (items.length) {
          openMapClusterDrawer({
            key: `loc_${lid}`,
            title: loc.name,
            locationNames: [loc.name],
            lat: loc.center_lat,
            lon: loc.center_lon,
            count: items.length,
            items,
          });
        }
      });
    });
  }

  function openMapClusterDrawer(cluster) {
    if (!cluster || !cluster.items || !cluster.items.length) return;
    state.activeMapCluster = cluster;
    el.mapPinDrawer?.classList.add("hidden");
    setMapPinPickMode(false);

    el.mapDrawerTitle.textContent = cluster.title || "拍摄地点";
    el.mapDrawerSub.textContent = `${cluster.count} 张照片 · 点击照片直接预览大图`;

    const uniqueLocIds = Array.from(
      new Set(cluster.items.map((x) => x.location_id).filter((id) => id !== null && id !== undefined))
    );
    const renameBtn = $("#btn-map-drawer-rename");
    if (renameBtn) {
      renameBtn.classList.toggle("hidden", uniqueLocIds.length !== 1);
      renameBtn.dataset.lid = uniqueLocIds.length === 1 ? String(uniqueLocIds[0]) : "";
    }

    el.mapDrawerPhotos.innerHTML = cluster.items
      .map((item, idx) => {
        const tagText =
          item.tag_names && item.tag_names.length
            ? item.tag_names.map((t) => Icons.catLabel(t)).slice(0, 2).join("·")
            : item.location_name || "";
        return `
          <div class="map-drawer-thumb" data-midx="${idx}" title="${escapeHtml(item.file_name)}">
            <img src="${escapeHtml(item.thumbnail_url)}" loading="lazy" decoding="async" alt="${escapeHtml(item.file_name)}" />
            ${tagText ? `<span class="mdt-tag">${escapeHtml(tagText)}</span>` : ""}
          </div>
        `;
      })
      .join("");

    el.mapDrawerPhotos.querySelectorAll(".map-drawer-thumb").forEach((card) => {
      card.addEventListener("click", () => {
        const idx = Number(card.dataset.midx);
        // Load cluster photos as Lightbox context so left/right arrows browse right through this spot!
        state.photos = cluster.items.map((it, i) => ({
          ...it,
          _index: i,
          file_ext: (it.file_name.split(".").pop() || "JPG").toUpperCase(),
          has_live_video: Boolean(it.is_live),
        }));
        state.photoMap.clear();
        state.photos.forEach((p) => state.photoMap.set(p.id, p));
        openLightbox(idx);
      });
    });

    el.mapPhotoDrawer.classList.remove("hidden");
  }

  function setMapPinPickMode(enabled) {
    state.mapPinPickMode = Boolean(enabled);
    if (state.mapInstance) state.mapInstance.setPinPickMode(state.mapPinPickMode);
    const btn = $("#btn-map-pin-pick-coord");
    const lbl = $("#map-pick-coord-label");
    if (btn) btn.classList.toggle("active", state.mapPinPickMode);
    if (lbl) lbl.textContent = state.mapPinPickMode ? "请点击地图…" : "地图选点";
  }

  async function openMapPinDrawer() {
    el.mapPhotoDrawer?.classList.add("hidden");
    el.mapEmptyBanner?.classList.add("hidden");
    try {
      const data = await api("/api/v1/studio/photos?unlocated=true&trashed=false&limit=300");
      state.mapPinUnlocatedItems = data.items || [];
      state.mapPinSelectedIds.clear();
      // Default-select first up to 12 photos for effortless 1-click pinning
      state.mapPinUnlocatedItems.slice(0, 12).forEach((p) => state.mapPinSelectedIds.add(p.id));
      renderMapPinDrawerItems();

      const cityWrap = $("#map-pin-city-pills");
      if (cityWrap && !cityWrap.childElementCount) {
        cityWrap.innerHTML = QUICK_PIN_CITIES.map(
          (c) => `<button type="button" class="facet-pill" data-pin-city="${escapeHtml(c)}">${Icons.svg("mapPin", 11)}<span>${escapeHtml(c)}</span></button>`
        ).join("");
        cityWrap.querySelectorAll("[data-pin-city]").forEach((btn) => {
          btn.addEventListener("click", () => {
            applyMapPinLocation({ locationName: btn.dataset.pinCity });
          });
        });
      }

      el.mapPinDrawer.classList.remove("hidden");
    } catch (err) {
      toast(err.message);
    }
  }

  function renderMapPinDrawerItems() {
    const items = state.mapPinUnlocatedItems;
    const selCnt = state.mapPinSelectedIds.size;
    if (el.mapPinSelCount) {
      el.mapPinSelCount.textContent = items.length
        ? `已选 ${selCnt} / ${items.length} 张未定位照片`
        : "全部照片均已拥有地图坐标！";
    }
    const selAllBtn = $("#btn-map-pin-select-all");
    if (selAllBtn) {
      selAllBtn.textContent = selCnt === items.length && items.length > 0 ? "清空选择" : "全选";
    }

    if (!items.length) {
      el.mapPinThumbs.innerHTML = `<div class="empty-mini" style="grid-column:1/-1;">没有待标注的未定位照片</div>`;
      return;
    }

    el.mapPinThumbs.innerHTML = items
      .map((p) => {
        const sel = state.mapPinSelectedIds.has(p.id);
        return `
          <div class="map-pin-thumb ${sel ? "selected" : ""}" data-pin-pid="${escapeHtml(p.id)}" title="${escapeHtml(p.file_name)}">
            <img src="${escapeHtml(p.thumbnail_url)}" loading="lazy" decoding="async" alt="" />
          </div>
        `;
      })
      .join("");

    el.mapPinThumbs.querySelectorAll(".map-pin-thumb").forEach((node) => {
      node.addEventListener("click", () => {
        const pid = node.dataset.pinPid;
        if (state.mapPinSelectedIds.has(pid)) state.mapPinSelectedIds.delete(pid);
        else state.mapPinSelectedIds.add(pid);
        node.classList.toggle("selected", state.mapPinSelectedIds.has(pid));
        if (el.mapPinSelCount) {
          el.mapPinSelCount.textContent = `已选 ${state.mapPinSelectedIds.size} / ${items.length} 张未定位照片`;
        }
      });
    });
  }

  async function applyMapPinLocation({ locationName = "", lat = null, lon = null }) {
    const ids = Array.from(state.mapPinSelectedIds);
    if (!ids.length) {
      toast("请先在面板中点选至少 1 张照片");
      return;
    }
    const body = { photo_ids: ids, location_name: locationName };
    if (lat !== null && lon !== null) {
      body.lat = lat;
      body.lon = lon;
    }
    try {
      const res = await api("/api/v1/studio/photos/location", { method: "POST", body });
      setMapPinPickMode(false);
      if (el.mapPinCityInput) el.mapPinCityInput.value = "";
      toast(`已将 ${ids.length} 张照片落点至「${res.location_name || locationName || "地图选点"}」`);
      await refreshBootstrap();
      await loadAndRenderMap(false);
      if (res.center_lat !== null && res.center_lat !== undefined && state.mapInstance) {
        state.mapInstance.flyTo(res.center_lat, res.center_lon, Math.max(5.5, state.mapInstance.zoom), true);
      }
      // Refresh remaining unlocated items in pin drawer if more remain
      const remaining = state.mapPinUnlocatedItems.filter((p) => !state.mapPinSelectedIds.has(p.id));
      state.mapPinUnlocatedItems = remaining;
      state.mapPinSelectedIds.clear();
      if (remaining.length > 0) {
        remaining.slice(0, 12).forEach((p) => state.mapPinSelectedIds.add(p.id));
        renderMapPinDrawerItems();
      } else {
        el.mapPinDrawer.classList.add("hidden");
      }
    } catch (err) {
      toast(err.message);
    }
  }

  function openMergeLocationsModal() {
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
  }

  // ==================== 重复照片检索与三模式合并清理引擎 ====================
  async function refreshDuplicateBadgeCount() {
    try {
      const rep = await api(`/api/v1/studio/duplicates?mode=${encodeURIComponent(state.dupMode || "strict")}`);
      state.dupReport = rep;
      const badge = $("#count-duplicates");
      if (badge) badge.textContent = rep.total_groups || 0;
    } catch (_) {}
  }

  async function loadAndRenderDuplicates() {
    document.querySelectorAll("[data-dup-mode]").forEach((b) => {
      b.classList.toggle("active", b.dataset.dupMode === state.dupMode);
    });
    try {
      const rep = await api(`/api/v1/studio/duplicates?mode=${encodeURIComponent(state.dupMode)}`);
      state.dupReport = rep;
      const badge = $("#count-duplicates");
      if (badge) badge.textContent = rep.total_groups || 0;

      // Initialize keep choice per group (defaulting to highest-quality recommended item)
      for (const g of rep.groups || []) {
        const curKeep = state.dupKeepChoices.get(g.group_id);
        const validKeys = new Set((g.items || []).map((it) => it.item_key));
        if (!curKeep || !validKeys.has(curKeep)) {
          state.dupKeepChoices.set(g.group_id, g.recommended_keep_key);
        }
      }

      updateViewHeader();
      renderDuplicatesList();
    } catch (err) {
      toast(`检索重复照片失败: ${err.message}`);
    }
  }

  function _buildResolutionPayloadForGroup(g) {
    const keepKey = state.dupKeepChoices.get(g.group_id) || g.recommended_keep_key;
    const dropKeys = (g.items || []).map((it) => it.item_key).filter((k) => k !== keepKey);
    return { keep_key: keepKey, drop_keys: dropKeys };
  }

  function _computeSelectedReclaimBytes(groups) {
    let sum = 0;
    for (const g of groups) {
      const keepKey = state.dupKeepChoices.get(g.group_id) || g.recommended_keep_key;
      for (const it of g.items || []) {
        if (it.item_key !== keepKey) sum += it.file_size || 0;
      }
    }
    return sum;
  }

  function renderDuplicatesList() {
    const rep = state.dupReport || { groups: [], total_groups: 0, reclaimable_bytes: 0 };
    const groups = rep.groups || [];
    const reclaimBytes = _computeSelectedReclaimBytes(groups);

    if (el.dupBatchActions) {
      el.dupBatchActions.classList.toggle("hidden", groups.length === 0);
    }
    const restoreIgBtn = $("#btn-dup-restore-ignored");
    const restoreIgLbl = $("#dup-restore-ignored-label");
    const ignoredCnt = Number(rep.ignored_files_count || 0);
    if (restoreIgBtn && restoreIgLbl) {
      restoreIgBtn.classList.toggle("hidden", ignoredCnt === 0);
      if (ignoredCnt > 0) {
        restoreIgLbl.textContent = `恢复已隐藏索引 (${ignoredCnt})`;
      }
    }

    const delLbl = $("#dup-batch-delete-label");
    if (delLbl) {
      delLbl.textContent = reclaimBytes > 0 ? `彻底删除磁盘副本 (省 ${formatBytes(reclaimBytes)})` : "彻底删除磁盘副本";
    }

    const unscannedCnt = Number(rep.unscanned_count || 0);
    const unscannedNoticeHtml =
      unscannedCnt > 0 && state.dupMode !== "exact"
        ? `
          <div class="dup-strategy-banner" style="margin-bottom:12px;border-color:rgba(71,168,255,0.45);">
            <div class="dup-strat-item" style="flex:1;">
              <b>提示 · 尚有 ${unscannedCnt} 张「待扫描」照片未提取视觉特征</b>
              <span>100% 字节相同的精确重复文件已自动识别完毕；如需对这 ${unscannedCnt} 张新照片进行跨分辨率压缩副本与连拍相似查重，请先点击左侧目录的「扫描」按钮。</span>
            </div>
          </div>
        `
        : "";

    if (!groups.length) {
      el.dupGroupsList.innerHTML = `
        ${unscannedNoticeHtml}
        <div class="empty-state" style="position:static;padding:48px 20px;">
          <div class="empty-illustration">${Icons.svg("shieldCheck", 34)}</div>
          <h3>未发现重复照片</h3>
          <p>当前筛选灵敏度下没有重复或高度冗余的照片副本${ignoredCnt > 0 ? `（另有 ${ignoredCnt} 个文件已被隐藏索引，可点击上方「恢复已隐藏索引」找回）` : "，您也可以尝试切换到「含连拍近似照片」检查连拍照片"}。</p>
        </div>
      `;
      return;
    }

    el.dupGroupsList.innerHTML =
      unscannedNoticeHtml +
      groups
        .map((g, gIdx) => {
        const keepKey = state.dupKeepChoices.get(g.group_id) || g.recommended_keep_key;
        const grpSave = _computeSelectedReclaimBytes([g]);
        const isExact = g.group_kind === "exact_files";
        const itemsHtml = (g.items || [])
          .map((it, iIdx) => {
            const isKeeper = it.item_key === keepKey;
            const resText = it.width > 0 ? `${it.width}×${it.height}` : "—";
            const flags = [it.file_ext, resText, formatBytes(it.file_size)];
            if (it.has_gps) flags.push("含GPS");
            else if (it.has_camera_exif) flags.push("含EXIF");
            if (it.is_live) flags.push("LIVE");
            const tagsLine =
              it.tag_names && it.tag_names.length
                ? it.tag_names.map((t) => Icons.catLabel(t)).slice(0, 3).join(" · ")
                : "";

            return `
              <div class="dup-item-card ${isKeeper ? "is-keeper" : ""}" data-gidx="${gIdx}" data-ikey="${escapeHtml(it.item_key)}">
                <div class="dup-thumb-box" data-dup-preview="${gIdx}:${iIdx}" title="点击查看大图对比">
                  <img src="${escapeHtml(it.thumbnail_url)}" loading="lazy" decoding="async" alt="${escapeHtml(it.file_name)}" />
                </div>
                <div class="dup-item-info">
                  <div>
                    <div class="dup-item-name" title="${escapeHtml(it.file_path)}">${escapeHtml(it.file_name)}</div>
                    <div class="dup-item-specs">${escapeHtml(flags.join(" · "))}${tagsLine ? ` · ${escapeHtml(tagsLine)}` : ""}</div>
                    <div class="dup-item-folder" title="${escapeHtml(it.file_path)}">${escapeHtml(it.file_path)}</div>
                  </div>
                  <button type="button" class="dup-keep-btn" data-set-keep="${gIdx}" data-ikey="${escapeHtml(it.item_key)}">
                    ${isKeeper ? "★ 保留主图" + (it.is_recommended ? " (最佳)" : "") : "改留此张"}
                  </button>
                </div>
              </div>
            `;
          })
          .join("");

        return `
          <div class="dup-group-card" data-gid="${escapeHtml(g.group_id)}">
            <div class="dup-group-header">
              <div class="dup-group-meta">
                <span class="dup-kind-badge ${isExact ? "exact" : ""}">${escapeHtml(g.badge_label)}</span>
                <span class="dup-save-pill">共 ${g.items.length} 张 · 清理后可省 ${formatBytes(grpSave)}</span>
              </div>
              <div class="dup-group-btns">
                <button type="button" class="tactile-btn btn-blue compact-tactile" data-dup-act="smart_merge_trash" data-gidx="${gIdx}" title="合并标签与地点至保留主图，其余移入回收站（不删磁盘原文件）">
                  合并至回收站
                </button>
                <button type="button" class="secondary-btn compact-tactile" data-dup-act="unlink_library_only" data-gidx="${gIdx}" title="合并元数据后仅从图库隐藏多余记录，不删磁盘原文件">
                  仅移除索引
                </button>
                <button type="button" class="danger-outline-btn compact-tactile" data-dup-act="delete_disk_duplicates" data-gidx="${gIdx}" title="合并元数据后永久删除磁盘多余副本">
                  删磁盘副本
                </button>
              </div>
            </div>
            <div class="dup-items-grid">${itemsHtml}</div>
          </div>
        `;
      })
      .join("");

    el.dupGroupsList.querySelectorAll("[data-set-keep]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const g = groups[Number(btn.dataset.setKeep)];
        if (!g) return;
        state.dupKeepChoices.set(g.group_id, btn.dataset.ikey);
        updateViewHeader();
        renderDuplicatesList();
      });
    });

    el.dupGroupsList.querySelectorAll("[data-dup-preview]").forEach((box) => {
      box.addEventListener("click", () => {
        const [gIdxStr, iIdxStr] = box.dataset.dupPreview.split(":");
        const g = groups[Number(gIdxStr)];
        if (!g || !g.items?.length) return;
        state.photos = g.items.map((it, i) => ({
          ...it,
          id: it.photo_id,
          _index: i,
          has_live_video: Boolean(it.is_live),
        }));
        state.photoMap.clear();
        state.photos.forEach((p) => state.photoMap.set(p.id, p));
        openLightbox(Number(iIdxStr));
      });
    });

    el.dupGroupsList.querySelectorAll("[data-dup-act]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const g = groups[Number(btn.dataset.gidx)];
        if (!g) return;
        const strategy = btn.dataset.dupAct;
        const grpSave = _computeSelectedReclaimBytes([g]);
        if (strategy === "delete_disk_duplicates") {
          const ok = window.confirm(
            `确认对本组执行「方式 3：物理删除磁盘副本」？\n\n• 保留主图的标签与地点将自动合并保留\n• 其余 ${g.items.length - 1} 个磁盘重复文件将被永久删除（预计释放 ${formatBytes(grpSave)}）`
          );
          if (!ok) return;
        }
        await executeDuplicateResolution([_buildResolutionPayloadForGroup(g)], strategy);
      });
    });
  }

  async function executeDuplicateResolution(groupsPayload, strategy) {
    if (!groupsPayload.length) return;
    try {
      const res = await api("/api/v1/studio/duplicates/resolve", {
        method: "POST",
        body: { strategy, groups: groupsPayload },
      });
      if (strategy === "smart_merge_trash") {
        toast(`已完成 ${res.resolved_groups} 组智能合并，${res.trashed_photos} 张重复照片已移入回收站（原文件未删除）`);
      } else if (strategy === "unlink_library_only") {
        toast(`已隐藏 ${res.unlinked_files} 个冗余图库索引（磁盘原文件完好保留，随时可点击「恢复已隐藏索引」找回）`);
      } else if (res.failed_disk_files > 0) {
        toast(`已删除 ${res.deleted_disk_files} 个重复文件；有 ${res.failed_disk_files} 个文件因目录权限未能删除`);
      } else {
        toast(`已彻底删除 ${res.deleted_disk_files} 个磁盘重复文件，释放 ${formatBytes(res.freed_bytes)} 空间`);
      }
      await refreshBootstrap();
      await loadAndRenderDuplicates();
    } catch (err) {
      toast(err.message);
    }
  }

  // ==================== 照片检索与头部状态 ====================
  async function loadPhotos(resetScroll = true) {
    if (state.navMode === "map") {
      clearActiveHoverVideo();
      el.viewport.classList.add("hidden");
      el.duplicatesViewport?.classList.add("hidden");
      el.selectionDock.classList.add("hidden");
      el.mapViewport.classList.remove("hidden");
      await loadAndRenderMap(resetScroll);
      return;
    }

    if (state.navMode === "duplicates") {
      clearActiveHoverVideo();
      setMapPinPickMode(false);
      el.viewport.classList.add("hidden");
      el.mapViewport?.classList.add("hidden");
      el.selectionDock.classList.add("hidden");
      el.duplicatesViewport?.classList.remove("hidden");
      await loadAndRenderDuplicates();
      return;
    }

    setMapPinPickMode(false);
    el.mapViewport?.classList.add("hidden");
    el.duplicatesViewport?.classList.add("hidden");
    el.viewport.classList.remove("hidden");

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
    } catch (err) {
      toast(`查询失败: ${err.message}`);
    }
  }

  function updateViewHeader() {
    const isMap = state.navMode === "map";
    const isDups = state.navMode === "duplicates";
    el.btnBackToMap?.classList.toggle("hidden", isMap || isDups || !state.cameFromMap);
    el.btnMapOpenPinner?.classList.toggle("hidden", !isMap);
    el.btnMapMergeLocs?.classList.toggle("hidden", !isMap || (state.locations || []).length < 2);
    el.btnSelectAll.classList.toggle("hidden", isMap || isDups);
    renderVlmAndProbeStatus();

    if (isDups) {
      const rep = state.dupReport || { groups: [], total_groups: 0, total_redundant_items: 0 };
      const reclaim = _computeSelectedReclaimBytes(rep.groups || []);
      el.viewTitle.textContent = "重复照片清理";
      el.viewSubtitle.textContent =
        rep.total_groups > 0
          ? `${rep.total_groups} 组重复 (${rep.total_redundant_items} 张冗余) · 可省 ${formatBytes(reclaim)}`
          : "0 组重复";
      el.btnEmptyTrash.classList.add("hidden");
      el.activeChips.innerHTML = "";
      el.emptyState.classList.add("hidden");
      return;
    }

    if (isMap) {
      const ptsCnt = state.mapData?.located_on_map ?? Math.max(0, (state.stats?.total_photos || 0) - (state.stats?.unlocated_count || 0));
      const unlocCnt = state.mapData?.unlocated_count ?? (state.stats?.unlocated_count || 0);
      const locAlbumsCnt = (state.mapData?.locations || state.locations || []).length;
      el.viewTitle.textContent = "地图足迹";
      el.viewSubtitle.textContent = `已定位 ${ptsCnt} 张 · ${locAlbumsCnt} 个地点`;
      const pinnerTxt = $("#map-pinner-btn-text");
      if (pinnerTxt) {
        pinnerTxt.textContent = unlocCnt > 0 ? `标注未定位 (${unlocCnt})` : "地图落点标注";
      }
      el.btnEmptyTrash.classList.add("hidden");
      el.activeChips.innerHTML = "";
      el.emptyState.classList.add("hidden");
      return;
    }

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

    const scanUnscannedBtn = $("#btn-scan-unscanned");
    const scanUnscannedTxt = $("#btn-scan-unscanned-text");
    if (scanUnscannedBtn && scanUnscannedTxt) {
      const isJobRunning = Boolean(state.activeJob && state.activeJob.status === "running");
      let unscannedTargetCnt = 0;
      if (!isJobRunning && state.navMode !== "trash") {
        if (state.navMode === "folder" && state.activeFolderId > 0) {
          const cf = state.folders.find((x) => x.id === state.activeFolderId);
          unscannedTargetCnt = Number(cf?.unscanned_count || 0);
        } else {
          unscannedTargetCnt = Number(state.stats?.unscanned_count || 0);
        }
      }
      if (unscannedTargetCnt > 0) {
        scanUnscannedTxt.textContent = `开始扫描识别 (${unscannedTargetCnt} 张)`;
        scanUnscannedBtn.classList.remove("hidden");
      } else {
        scanUnscannedBtn.classList.add("hidden");
      }
    }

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
    clearActiveHoverVideo();
    for (const dom of state.mountedRows.values()) {
      dom.remove();
    }
    state.mountedRows.clear();
    state.virtualRows = [];
    state.rowOffsets = [];
    state.tileLayoutMap.clear();

    if (!state.photos.length) {
      state.totalCanvasHeight = 0;
      state.lastLayoutWidth = Math.max(320, el.viewport.clientWidth - 40);
      el.canvas.style.height = "0px";
      return;
    }

    const availWidth = Math.max(320, el.viewport.clientWidth - 40);
    state.lastLayoutWidth = availWidth;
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
    const overscan = 260;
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
        if (activeHoverTileId && dom.querySelector(`.photo-tile[data-id="${CSS.escape(activeHoverTileId)}"]`)) {
          clearActiveHoverVideo();
        }
        if (!forceRefresh) {
          // 取消已滑出视口但尚未下载完的图片请求，避免占用 HTTP 并发连接阻塞当前屏照片
          dom.querySelectorAll("img.tile-img").forEach((img) => {
            if (!img.complete) img.removeAttribute("src");
          });
        }
        dom.remove();
        state.mountedRows.delete(rIdx);
      }
    }

    const frag = document.createDocumentFragment();
    for (let rIdx = startIdx; rIdx < endIdx; rIdx++) {
      if (state.mountedRows.has(rIdx)) continue;
      const row = rows[rIdx];
      const isPriority = rIdx - startIdx < 3;
      const dom = row.type === "header" ? createDateHeaderDom(row, rIdx) : createTilesRowDom(row, isPriority);
      state.mountedRows.set(rIdx, dom);
      frag.appendChild(dom);
    }
    if (frag.childNodes.length > 0) {
      el.canvas.appendChild(frag);
      el.canvas.querySelectorAll("img.tile-img:not(.is-cached):not(.is-loaded)").forEach((img) => {
        if (img.complete) img.classList.add("is-cached");
      });
    }
  }

  function createDateHeaderDom(row, rowIndex) {
    const div = document.createElement("div");
    div.className = "v-date-row";
    div.dataset.rowIndex = String(rowIndex);
    div.style.top = `${row.top}px`;
    div.innerHTML = `
      <div class="date-title">
        <span>${escapeHtml(formatChineseDate(row.date))}</span>
        <span class="date-count">${row.photoIds.length} 张</span>
      </div>
      <button class="date-select-btn" type="button">选择当天</button>
    `;
    return div;
  }

  function formatTileTagsText(p) {
    if (p.tag_names && p.tag_names.length) {
      const labels = p.tag_names.map((t) => Icons.catLabel(t));
      return labels.slice(0, 3).join(" · ") + (labels.length > 3 ? ` +${labels.length - 3}` : "");
    }
    if (p.status === "unscanned") return "待扫描";
    if (p.ai_status !== "done") return "待识别";
    return "未分类";
  }

  function createTilesRowDom(row, isPriority = false) {
    const wrapper = document.createElement("div");
    wrapper.className = "v-tile-row";
    wrapper.style.top = `${row.top}px`;
    wrapper.style.height = `${row.height}px`;
    const prioAttr = isPriority ? ' fetchpriority="high"' : "";

    const htmlParts = [];
    for (const t of row.tiles) {
      const p = t.photo;
      const isSel = state.selectedIds.has(p.id);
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

      const isUntagged = !p.tag_names || !p.tag_names.length;
      const catText = isUntagged ? "" : formatTileTagsText(p);
      const faceBadge =
        p.face_count > 0 ? `<span class="tile-faces">${Icons.svg("user", 11)}<span>${p.face_count}</span></span>` : "";
      const footerHtml =
        !isUntagged || faceBadge
          ? `<div class="tile-footer">${
              catText
                ? `<span class="tile-cat" title="${escapeHtml((p.tag_names || []).join(", "))}">${escapeHtml(catText)}</span>`
                : `<span></span>`
            }${faceBadge}</div>`
          : "";

      htmlParts.push(`
        <div class="photo-tile${isSel ? " selected" : ""}" data-id="${escapeHtml(p.id)}" style="left:${t.left}px;width:${t.size}px;height:${t.size}px">
          <div class="tile-check" data-check="${escapeHtml(p.id)}">${isSel ? CHECK_SVG : ""}</div>
          ${badges.length ? `<div class="tile-badges">${badges.join("")}</div>` : ""}
          <img class="tile-img" src="${escapeHtml(p.thumbnail_url)}" width="${t.size}" height="${t.size}" decoding="async"${prioAttr} draggable="false" alt="${escapeHtml(p.file_name)}" />
          ${footerHtml}
        </div>
      `);
    }
    wrapper.innerHTML = htmlParts.join("");
    // 已命中浏览器内存缓存的图片直接同步标记，零闪烁零过渡开销
    wrapper.querySelectorAll("img.tile-img").forEach((img) => {
      if (img.complete && img.naturalWidth > 0) {
        img.classList.add("is-cached");
      }
    });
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
    el.viewport.classList.toggle("selection-mode", state.selectedIds.size > 0);
    el.canvas.querySelectorAll(".photo-tile").forEach((tile) => {
      const pid = String(tile.dataset.id);
      const sel = state.selectedIds.has(pid);
      if (tile.classList.contains("selected") === sel) return;
      tile.classList.toggle("selected", sel);
      const chk = tile.querySelector(".tile-check");
      if (chk) chk.innerHTML = sel ? CHECK_SVG : "";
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
    let lastClientX = 0;
    let lastClientY = 0;
    let marqueeRaf = 0;
    let cachedRect = null;
    let baseSelection = new Set();

    const updateMarquee = () => {
      marqueeRaf = 0;
      if (!dragging || !cachedRect) return;
      const curX = Math.max(0, Math.min(el.viewport.clientWidth, lastClientX - cachedRect.left));
      const curY = Math.max(0, lastClientY - cachedRect.top + el.viewport.scrollTop);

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
      const rows = state.virtualRows;
      let lo = 0;
      let hi = rows.length - 1;
      let rIdx = rows.length;
      while (lo <= hi) {
        const mid = (lo + hi) >> 1;
        if (rows[mid].top + rows[mid].height < y1) {
          lo = mid + 1;
        } else {
          rIdx = mid;
          hi = mid - 1;
        }
      }
      for (; rIdx < rows.length && rows[rIdx].top <= y2; rIdx++) {
        const row = rows[rIdx];
        if (row.type !== "tiles") continue;
        const ty1 = row.top;
        for (const t of row.tiles) {
          const tx1 = t.left + canvasOffsetX;
          const tx2 = tx1 + t.size;
          const ty2 = ty1 + t.size;
          if (tx1 < x2 && tx2 > x1 && ty1 < y2 && ty2 > y1) {
            nextSel.add(t.photo.id);
          }
        }
      }

      let changed = nextSel.size !== state.selectedIds.size;
      if (!changed) {
        for (const id of nextSel) {
          if (!state.selectedIds.has(id)) {
            changed = true;
            break;
          }
        }
      }
      if (changed) {
        state.selectedIds = nextSel;
        syncMountedSelectionClasses();
        updateSelectionDock();
      }
    };

    el.viewport.addEventListener("mousedown", (e) => {
      if (e.button !== 0) return;
      if (e.target.closest(".photo-tile") || e.target.closest(".date-select-btn") || e.target.closest("button")) {
        return;
      }
      cachedRect = el.viewport.getBoundingClientRect();
      startX = e.clientX - cachedRect.left;
      startY = e.clientY - cachedRect.top + el.viewport.scrollTop;
      baseSelection = e.shiftKey || e.ctrlKey || e.metaKey ? new Set(state.selectedIds) : new Set();
      dragging = true;
    });

    window.addEventListener("mousemove", (e) => {
      if (!dragging) return;
      lastClientX = e.clientX;
      lastClientY = e.clientY;
      if (!marqueeRaf) {
        marqueeRaf = window.requestAnimationFrame(updateMarquee);
      }
    });

    window.addEventListener("mouseup", () => {
      if (dragging) {
        dragging = false;
        cachedRect = null;
        if (marqueeRaf) {
          window.cancelAnimationFrame(marqueeRaf);
          marqueeRaf = 0;
        }
        el.marqueeBox.classList.add("hidden");
      }
    });
  }

  // ==================== Lightbox 与双层检查器 ====================
  function preloadNeighborPreview(idx) {
    if (idx < 0 || idx >= state.photos.length) return;
    const np = state.photos[idx];
    const url = np.preview_url || `/api/v1/photos/${np.id}/preview`;
    if (preloadedPreviews.has(url)) return;
    preloadedPreviews.add(url);
    if (preloadedPreviews.size > 48) {
      const oldest = preloadedPreviews.values().next().value;
      preloadedPreviews.delete(oldest);
    }
    const img = new Image();
    img.decoding = "async";
    img.src = url;
  }

  async function openLightbox(index) {
    if (index < 0 || index >= state.photos.length) return;
    clearActiveHoverVideo();
    state.lightboxOpen = true;
    state.lightboxIndex = index;
    resetLightboxTransform();
    stopLightboxLiveVideo();

    const p = state.photos[index];
    const token = ++lbLoadToken;
    el.lightbox.classList.remove("hidden");
    el.lbFilename.textContent = p.file_name;

    const fmt = p.is_live ? `LIVE · ${(p.file_ext || "JPG").toUpperCase()}` : (p.file_ext || "JPG").toUpperCase();
    el.lbFormatBadge.textContent = fmt;
    el.lbFormatBadge.classList.remove("hidden");
    el.lbLiveBtn.classList.toggle("hidden", !(p.is_live && p.has_live_video));

    el.lbImage.classList.remove("hidden");
    const previewUrl = p.preview_url || `/api/v1/photos/${p.id}/preview`;
    if (preloadedPreviews.has(previewUrl)) {
      el.lbImage.src = previewUrl;
    } else {
      // 先立即展示已在内存中的缩略图（0ms 响应不白屏），后台异步解码 1280px 预览图后无感替换
      if (p.thumbnail_url) el.lbImage.src = p.thumbnail_url;
      const hi = new Image();
      hi.decoding = "async";
      hi.src = previewUrl;
      const swapToHi = () => {
        if (state.lightboxOpen && lbLoadToken === token) {
          preloadedPreviews.add(previewUrl);
          el.lbImage.src = previewUrl;
          preloadNeighborPreview(index + 1);
          preloadNeighborPreview(index - 1);
        }
      };
      if (hi.decode) {
        hi.decode().then(swapToHi).catch(() => {
          hi.onload = swapToHi;
        });
      } else {
        hi.onload = swapToHi;
      }
    }
    preloadNeighborPreview(index + 1);
    preloadNeighborPreview(index - 1);

    renderInspector(p, null);

    try {
      const detail = await api(`/api/v1/photos/${p.id}`);
      if (state.lightboxOpen && lbLoadToken === token) {
        renderInspector(p, detail);
      }
    } catch (_) {}
  }

  function closeLightbox() {
    lbLoadToken++;
    stopLightboxLiveVideo();
    state.lightboxOpen = false;
    el.lightbox.classList.add("hidden");
    el.lbImage.removeAttribute("src");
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

  const LB_MIN_ZOOM = 0.5;
  const LB_MAX_ZOOM = 6;
  let lbWheelIdleTimer = 0;

  function getActiveLightboxMediaEl() {
    return !el.lbLiveVideo.classList.contains("hidden") ? el.lbLiveVideo : el.lbImage;
  }

  function clampLightboxPan() {
    const z = state.lightboxZoom;
    if (z <= 1.001) {
      state.lightboxPanX = 0;
      state.lightboxPanY = 0;
      return;
    }
    const stageW = el.lbStage?.clientWidth || window.innerWidth * 0.72;
    const stageH = el.lbStage?.clientHeight || window.innerHeight * 0.82;
    const mediaEl = getActiveLightboxMediaEl();
    const baseW = mediaEl?.offsetWidth || stageW * 0.8;
    const baseH = mediaEl?.offsetHeight || stageH * 0.8;

    // Allow panning edge-to-edge across the entire zoomed photo (including narrow portrait / wide panorama photos)
    const maxPanX = Math.max((baseW * z - stageW) / 2 + 40, (baseW * (z - 1)) / 2);
    const maxPanY = Math.max((baseH * z - stageH) / 2 + 40, (baseH * (z - 1)) / 2);

    state.lightboxPanX = Math.max(-maxPanX, Math.min(maxPanX, state.lightboxPanX));
    state.lightboxPanY = Math.max(-maxPanY, Math.min(maxPanY, state.lightboxPanY));
  }

  function resetLightboxTransform() {
    state.lightboxZoom = 1;
    state.lightboxPanX = 0;
    state.lightboxPanY = 0;
    el.lbStage?.classList.remove("is-panning");
    applyLightboxZoom();
  }

  function zoomLightboxAt(targetZoom, anchorClientX = null, anchorClientY = null) {
    const oldZ = state.lightboxZoom;
    const newZ = Math.min(LB_MAX_ZOOM, Math.max(LB_MIN_ZOOM, +targetZoom.toFixed(3)));
    if (Math.abs(newZ - oldZ) < 0.001) return;

    if (newZ <= 1.001) {
      state.lightboxZoom = newZ;
      state.lightboxPanX = 0;
      state.lightboxPanY = 0;
    } else if (anchorClientX !== null && anchorClientY !== null && el.lbStage) {
      const rect = el.lbStage.getBoundingClientRect();
      const ox = anchorClientX - (rect.left + rect.width / 2);
      const oy = anchorClientY - (rect.top + rect.height / 2);
      const ratio = newZ / oldZ;
      state.lightboxPanX = ox - (ox - state.lightboxPanX) * ratio;
      state.lightboxPanY = oy - (oy - state.lightboxPanY) * ratio;
      state.lightboxZoom = newZ;
    } else {
      const ratio = newZ / oldZ;
      state.lightboxPanX *= ratio;
      state.lightboxPanY *= ratio;
      state.lightboxZoom = newZ;
    }

    clampLightboxPan();
    applyLightboxZoom();
  }

  function applyLightboxZoom() {
    const px = Math.round(state.lightboxPanX * 10) / 10;
    const py = Math.round(state.lightboxPanY * 10) / 10;
    el.lbMediaWrap.style.transform = `translate3d(${px}px, ${py}px, 0) scale(${state.lightboxZoom})`;
    el.lbZoomText.textContent = `${Math.round(state.lightboxZoom * 100)}%`;
    el.lbStage?.classList.toggle("is-zoomed", state.lightboxZoom > 1.001);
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
      el.lbLocationBox.querySelector("[data-jump-loc]")?.addEventListener("click", async () => {
        if (!locObj.id) return;
        closeLightbox();
        const targetLoc = state.locations.find((x) => x.id === Number(locObj.id));
        if (targetLoc && targetLoc.center_lat !== null && targetLoc.center_lat !== undefined) {
          state.navMode = "map";
          state.cameFromMap = false;
          renderSidebar();
          await loadPhotos(false);
          if (state.mapInstance) {
            state.mapInstance.flyTo(targetLoc.center_lat, targetLoc.center_lon, 10.5, true);
          }
        } else {
          state.navMode = "location";
          state.activeLocationId = Number(locObj.id);
          state.selectedTags = [];
          state.activeFolderId = 0;
          state.selectedPersonIds = [];
          renderSidebar();
          loadPhotos();
        }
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

  // ==================== 目录可视化浏览弹窗 (带超时与手动中断保护) ====================
  let fsBrowseAbortCtrl = null;
  let addFolderAbortCtrl = null;

  function abortPendingFolderRequests(showToast = false) {
    let aborted = false;
    if (fsBrowseAbortCtrl) {
      fsBrowseAbortCtrl.abort();
      fsBrowseAbortCtrl = null;
      aborted = true;
    }
    if (addFolderAbortCtrl) {
      addFolderAbortCtrl.abort();
      addFolderAbortCtrl = null;
      aborted = true;
      // Also notify backend to stop any newly spawned discover job immediately
      fetch("/api/v1/studio/jobs/cancel", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ job_id: null }),
      }).catch(() => {});
    }
    $("#btn-cancel-fs-browse")?.classList.add("hidden");
    $("#btn-cancel-folder-load")?.classList.add("hidden");
    const addBtn = $("#btn-confirm-add-folder");
    if (addBtn) {
      addBtn.disabled = false;
      addBtn.textContent = "导入目录";
    }
    if (aborted && showToast) {
      toast("已手动停止目录载入");
    }
  }

  async function openFolderModal() {
    abortPendingFolderRequests(false);
    el.folderModal.classList.remove("hidden");
    await browseDirectory(state.fsCurrentPath || "");
  }

  async function browseDirectory(targetPath) {
    if (fsBrowseAbortCtrl) {
      fsBrowseAbortCtrl.abort();
      fsBrowseAbortCtrl = null;
    }
    const ctrl = new AbortController();
    fsBrowseAbortCtrl = ctrl;
    const cancelBrowseBtn = $("#btn-cancel-fs-browse");
    cancelBrowseBtn?.classList.remove("hidden");
    el.fsDirList.innerHTML = `<div class="empty-mini">正在读取目录结构（如遇慢速网络盘可点击右上「停止读取」）…</div>`;

    const timeoutId = setTimeout(() => {
      if (fsBrowseAbortCtrl === ctrl) ctrl.abort("timeout");
    }, 10000);

    try {
      const q = targetPath ? `?path=${encodeURIComponent(targetPath)}` : "";
      const data = await api(`/api/v1/studio/fs/browse${q}`, { signal: ctrl.signal });
      if (fsBrowseAbortCtrl !== ctrl) return;
      state.fsCurrentPath = data.current;
      state.fsParentPath = data.parent || "";
      el.fsCurrentPath.textContent = data.current;
      el.folderPathInput.value = data.current;
      const truncHint = data.truncated ? " (大目录已快速截断预览)" : "";
      el.fsImgHint.textContent = data.direct_images > 0 ? `${data.direct_images}+ 张照片${truncHint}` : truncHint;

      const shortcuts = data.shortcuts || [];
      el.fsShortcuts.innerHTML = shortcuts
        .map((s) => `<button class="facet-pill" data-path="${escapeHtml(s.path)}">${Icons.svg("hardDrive", 12)}<span>${escapeHtml(s.label)}</span></button>`)
        .join("");
      el.fsShortcuts.querySelectorAll(".facet-pill").forEach((b) => {
        b.addEventListener("click", () => browseDirectory(b.dataset.path));
      });

      if (!data.dirs || !data.dirs.length) {
        el.fsDirList.innerHTML = `<div class="empty-mini">无子目录，可直接点击下方「导入目录」</div>`;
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
      if (ctrl.signal.aborted) {
        if (ctrl.signal.reason === "timeout") {
          el.fsDirList.innerHTML = `<div class="empty-mini">目录响应超时（可能为离线或超大网络盘），您可直接粘贴子目录路径导入或重试</div>`;
          toast("读取目录超时，已自动中断等待");
        } else {
          el.fsDirList.innerHTML = `<div class="empty-mini">已停止读取当前目录，请选择其他路径</div>`;
        }
        return;
      }
      el.fsDirList.innerHTML = `<div class="empty-mini">无法读取该目录：${escapeHtml(err.message)}</div>`;
      toast(err.message);
    } finally {
      clearTimeout(timeoutId);
      if (fsBrowseAbortCtrl === ctrl) {
        fsBrowseAbortCtrl = null;
        cancelBrowseBtn?.classList.add("hidden");
      }
    }
  }

  // ==================== SSE 实时事件流 ====================
  function connectSSE() {
    disconnectSSE();
    const es = new EventSource("/api/v1/studio/events");
    activeEventSource = es;
    let debounceTimer = null;

    const scheduleFullRefresh = (reloadGrid = false) => {
      if (debounceTimer) return;
      debounceTimer = setTimeout(async () => {
        debounceTimer = null;
        await refreshBootstrap();
        if (reloadGrid) await loadPhotos(false);
      }, 1800);
    };

    es.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data);
        if (msg.type === "job_progress") {
          const isDisc = String(msg.stage || "").startsWith("discover") || String(msg.job_id || "").startsWith("discover_");
          state.activeJob = mergeMonotonicJobState({
            ...(state.activeJob || {}),
            job_id: msg.job_id,
            job_type: isDisc ? "discover" : "scan",
            target_path: msg.target_path || state.activeJob?.target_path || "",
            status: "running",
            processed_items: msg.processed || 0,
            total_items: msg.total || 0,
          });
          renderEngineAndJobStatus();
          renderSidebar();
        } else if (msg.type === "scan_pass1_done" || msg.type === "folder_mounted") {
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
              if (catEl) {
                catEl.textContent = formatTileTagsText(p);
                catEl.classList.toggle("is-untagged", !p.tag_names || !p.tag_names.length);
              }
            }
          }
          scheduleFullRefresh(false);
        } else if (
          msg.type === "job_completed" ||
          msg.type === "refuse_completed" ||
          msg.type === "job_cancelled" ||
          msg.type === "folder_removed"
        ) {
          state.activeJob = null;
          if (jobPollTimer) {
            clearInterval(jobPollTimer);
            jobPollTimer = null;
          }
          renderEngineAndJobStatus();
          renderSidebar();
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
        state.cameFromMap = false;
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
    $("#btn-guide-unlocated")?.addEventListener("click", async () => {
      el.reanalyzeModal.classList.add("hidden");
      state.navMode = "map";
      state.cameFromMap = false;
      clearSelection();
      renderSidebar();
      await loadPhotos(false);
      await openMapPinDrawer();
    });
    $("#btn-guide-merge-loc")?.addEventListener("click", () => {
      el.reanalyzeModal.classList.add("hidden");
      openMergeLocationsModal();
    });
    $("#btn-guide-merge-person")?.addEventListener("click", () => {
      el.reanalyzeModal.classList.add("hidden");
      $("#btn-merge-persons").click();
    });

    // Immich 地图足迹控件与抽屉交互
    el.btnMapMergeLocs?.addEventListener("click", openMergeLocationsModal);
    el.btnMapOpenPinner?.addEventListener("click", openMapPinDrawer);
    $("#btn-map-banner-pin")?.addEventListener("click", openMapPinDrawer);
    el.btnBackToMap?.addEventListener("click", () => {
      state.navMode = "map";
      state.cameFromMap = false;
      state.activeLocationId = 0;
      clearSelection();
      renderSidebar();
      loadPhotos(false);
    });

    $("#btn-map-zoom-in")?.addEventListener("click", () => state.mapInstance?.zoomBy(1.1));
    $("#btn-map-zoom-out")?.addEventListener("click", () => state.mapInstance?.zoomBy(-1.1));
    $("#btn-map-fit")?.addEventListener("click", () => state.mapInstance?.fitAllPoints(true));
    $("#btn-map-style")?.addEventListener("click", () => {
      if (!state.mapInstance) return;
      const name = state.mapInstance.cycleStyle();
      toast(`已切换底图：${name}`);
    });
    document.querySelectorAll("[data-map-style]").forEach((pill) => {
      pill.addEventListener("click", () => {
        if (!state.mapInstance) return;
        state.mapInstance.setStyle(pill.dataset.mapStyle);
      });
    });

    $("#btn-map-drawer-close")?.addEventListener("click", () => {
      el.mapPhotoDrawer.classList.add("hidden");
      if (state.mapInstance) {
        state.mapInstance.activeClusterKey = "";
        state.mapInstance.requestRender(true);
      }
    });

    $("#btn-map-drawer-zoom")?.addEventListener("click", () => {
      const cl = state.activeMapCluster;
      if (!cl || !state.mapInstance) return;
      state.mapInstance.flyTo(cl.lat, cl.lon, Math.min(15.5, (state.mapInstance.zoom || 4) + 2.6), true);
    });

    $("#btn-map-drawer-grid")?.addEventListener("click", () => {
      const cl = state.activeMapCluster;
      if (!cl || !cl.items?.length) return;
      const uniqueLocIds = Array.from(
        new Set(cl.items.map((x) => x.location_id).filter((id) => id !== null && id !== undefined))
      );
      if (uniqueLocIds.length === 1) {
        state.cameFromMap = true;
        state.navMode = "location";
        state.activeLocationId = Number(uniqueLocIds[0]);
        state.selectedTags = [];
        state.activeFolderId = 0;
        state.selectedPersonIds = [];
        renderSidebar();
        loadPhotos();
      } else {
        // Multi-place macro cluster: render directly in the virtual grid!
        state.cameFromMap = true;
        state.navMode = "map_cluster";
        el.mapViewport.classList.add("hidden");
        el.viewport.classList.remove("hidden");
        state.photos = cl.items.map((it, idx) => ({
          ...it,
          _index: idx,
          ai_status: "done",
          file_ext: (it.file_name.split(".").pop() || "JPG").toUpperCase(),
          has_live_video: Boolean(it.is_live),
          taken_date: (it.taken_at || "").slice(0, 10) || "地图点位",
        }));
        state.totalCount = state.photos.length;
        state.totalBytes = 0;
        state.photoMap.clear();
        state.photos.forEach((p) => state.photoMap.set(p.id, p));
        renderSidebar();
        el.viewTitle.textContent = cl.title || "地图区域照片";
        el.viewSubtitle.textContent = `${state.totalCount} 张`;
        el.btnBackToMap.classList.remove("hidden");
        el.btnMapOpenPinner.classList.add("hidden");
        el.btnMapMergeLocs.classList.add("hidden");
        el.btnSelectAll.classList.remove("hidden");
        rebuildVirtualLayout();
        el.viewport.scrollTop = 0;
        renderVisibleVirtualRows(true);
      }
    });

    $("#btn-map-drawer-rename")?.addEventListener("click", async (e) => {
      const lid = Number(e.currentTarget.dataset.lid || 0);
      if (!lid) return;
      const oldName = el.mapDrawerTitle.textContent || "";
      const newName = window.prompt("重命名该地点：", oldName);
      if (newName && newName.trim() && newName.trim() !== oldName) {
        try {
          await api(`/api/v1/studio/locations/${lid}/rename`, {
            method: "POST",
            body: { name: newName.trim() },
          });
          toast(`已重命名为「${newName.trim()}」`);
          el.mapDrawerTitle.textContent = newName.trim();
          await refreshBootstrap();
          await loadAndRenderMap(false);
        } catch (err) {
          toast(err.message);
        }
      }
    });

    $("#btn-map-pin-close")?.addEventListener("click", () => {
      setMapPinPickMode(false);
      el.mapPinDrawer.classList.add("hidden");
    });

    $("#btn-map-pin-select-all")?.addEventListener("click", () => {
      const items = state.mapPinUnlocatedItems;
      if (!items.length) return;
      if (state.mapPinSelectedIds.size === items.length) {
        state.mapPinSelectedIds.clear();
      } else {
        items.forEach((p) => state.mapPinSelectedIds.add(p.id));
      }
      renderMapPinDrawerItems();
    });

    $("#btn-map-pin-apply-city")?.addEventListener("click", () => {
      const val = el.mapPinCityInput?.value.trim() || "";
      if (!val) {
        toast("请输入城市或地点名称，或点选上方城市胶囊");
        return;
      }
      applyMapPinLocation({ locationName: val });
    });

    el.mapPinCityInput?.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        $("#btn-map-pin-apply-city")?.click();
      }
    });

    $("#btn-map-pin-pick-coord")?.addEventListener("click", () => {
      if (!state.mapPinSelectedIds.size) {
        toast("请先点选需要落点的照片");
        return;
      }
      setMapPinPickMode(!state.mapPinPickMode);
      if (state.mapPinPickMode) {
        toast("十字准星已开启：直接在地图上单击目标位置即可完成落点");
      }
    });

    // 快慢双系统 VLM 网页交互绑定
    el.vlmCapsuleBtn?.addEventListener("click", openVlmSettingsTab);
    $("#btn-toggle-vlm-power")?.addEventListener("click", () => {
      const currentlyEnabled = Boolean(state.vlm?.enabled);
      toggleVlmDualSystem(!currentlyEnabled);
    });
    $("#chk-vlm-auto-untagged")?.addEventListener("change", async (e) => {
      const autoFlag = Boolean(e.target.checked);
      if (state.vlm?.enabled) {
        await toggleVlmDualSystem(true, autoFlag);
      } else if (state.vlm) {
        state.vlm.auto_fallback_untagged = autoFlag;
      }
    });
    el.btnVlmRescueUntagged?.addEventListener("click", () => triggerSelectiveVlmAnalyze("untagged"));
    $("#btn-settings-vlm-untagged")?.addEventListener("click", () => triggerSelectiveVlmAnalyze("untagged"));
    $("#btn-batch-vlm")?.addEventListener("click", () => {
      const ids = Array.from(state.selectedIds);
      if (!ids.length) return;
      triggerSelectiveVlmAnalyze("selected", ids);
    });
    $("#lb-vlm-one")?.addEventListener("click", () => {
      const p = state.photos[state.lightboxIndex];
      if (!p) return;
      triggerSelectiveVlmAnalyze("selected", [p.id]);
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
        state.navMode = "map";
        await refreshBootstrap();
        await loadPhotos(false);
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

    // 多人同框、人物展开收起与人物合并
    el.btnTogglePersonsExpand?.addEventListener("click", () => {
      state.personsExpanded = !state.personsExpanded;
      renderSidebar();
    });

    $("#btn-toggle-multi-person").addEventListener("click", () => {
      state.multiPersonMode = !state.multiPersonMode;
      renderSidebar();
    });

    // 重复照片清理页签与一键批量三策略
    document.querySelectorAll("[data-dup-mode]").forEach((tab) => {
      tab.addEventListener("click", () => {
        state.dupMode = tab.dataset.dupMode;
        loadAndRenderDuplicates();
      });
    });

    const runBatchDuplicates = async (strategy) => {
      const groups = state.dupReport?.groups || [];
      if (!groups.length) return;
      const reclaim = _computeSelectedReclaimBytes(groups);
      if (strategy === "delete_disk_duplicates") {
        const ok = window.confirm(
          `确认对全部 ${groups.length} 组重复照片执行「方式 3：物理删除磁盘副本」？\n\n• 每组标记为「★ 保留主图」的照片及合并后的标签/地点将完整保留\n• 其余冗余磁盘文件将被永久删除，预计释放 ${formatBytes(reclaim)} 空间`
        );
        if (!ok) return;
      } else if (strategy === "unlink_library_only") {
        const ok = window.confirm(
          `确认对全部 ${groups.length} 组重复照片执行「方式 2：仅移除图库索引」？\n（仅在图库中隐藏冗余条目，磁盘原文件不会改动）`
        );
        if (!ok) return;
      }
      const payloads = groups.map((g) => _buildResolutionPayloadForGroup(g));
      await executeDuplicateResolution(payloads, strategy);
    };

    $("#btn-dup-batch-merge-trash")?.addEventListener("click", () => runBatchDuplicates("smart_merge_trash"));
    $("#btn-dup-batch-unlink")?.addEventListener("click", () => runBatchDuplicates("unlink_library_only"));
    $("#btn-dup-batch-delete-disk")?.addEventListener("click", () => runBatchDuplicates("delete_disk_duplicates"));
    $("#btn-dup-restore-ignored")?.addEventListener("click", async () => {
      try {
        const res = await api("/api/v1/studio/duplicates/restore-ignored", { method: "POST" });
        toast(`已恢复 ${res.restored_files} 个之前被隐藏的重复文件索引`);
        await refreshBootstrap();
        await loadAndRenderDuplicates();
      } catch (err) {
        toast(err.message);
      }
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
      const isOpen = !el.advancedFilterPanel.classList.toggle("hidden");
      el.btnToggleFilters.classList.toggle("active", isOpen);
      el.btnToggleFilters.setAttribute("aria-expanded", String(isOpen));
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

    // 捕获缩略图加载完成事件，平滑渐显（无需给每张图单独挂 onload）
    const markTileImgReady = (e) => {
      const t = e.target;
      if (t && t.tagName === "IMG" && t.classList.contains("tile-img")) {
        t.classList.add("is-loaded");
      }
    };
    el.canvas.addEventListener("load", markTileImgReady, true);
    el.canvas.addEventListener("error", markTileImgReady, true);

    // 虚拟网格事件委托（避免为每张图片单独绑定监听器）
    el.canvas.addEventListener("click", (e) => {
      const dateBtn = e.target.closest(".date-select-btn");
      if (dateBtn) {
        const dateRow = dateBtn.closest(".v-date-row");
        const rIdx = dateRow ? Number(dateRow.dataset.rowIndex) : -1;
        const row = state.virtualRows[rIdx];
        if (!row || !row.photoIds) return;
        const allSelected = row.photoIds.every((id) => state.selectedIds.has(id));
        for (const id of row.photoIds) {
          if (allSelected) state.selectedIds.delete(id);
          else state.selectedIds.add(id);
        }
        syncMountedSelectionClasses();
        updateSelectionDock();
        return;
      }

      const tile = e.target.closest(".photo-tile");
      if (!tile) return;
      const p = state.photoMap.get(tile.dataset.id);
      if (!p) return;

      if (e.target.closest(".tile-check")) {
        e.stopPropagation();
        handlePhotoSelectClick(p, e.shiftKey);
        return;
      }

      if (state.selectedIds.size > 0 || e.shiftKey || e.ctrlKey || e.metaKey) {
        handlePhotoSelectClick(p, e.shiftKey);
      } else {
        openLightbox(p._index);
      }
    });

    // Apple Live Photo 悬停意图播放（220ms 防抖 + 全局最多一个视频实例）
    el.canvas.addEventListener("mouseover", (e) => {
      const tile = e.target.closest(".photo-tile");
      if (!tile || tile.contains(e.relatedTarget)) return;
      if (state.selectedIds.size > 0 || el.viewport.classList.contains("is-scrolling")) return;
      const p = state.photoMap.get(tile.dataset.id);
      if (!p || !p.is_live || !p.has_live_video || !p.live_url) return;
      if (activeHoverTileId === p.id) return;
      clearActiveHoverVideo();
      activeHoverTileId = p.id;
      activeHoverTimer = setTimeout(() => {
        activeHoverTimer = null;
        if (state.lightboxOpen || state.selectedIds.size > 0 || !tile.isConnected) return;
        const vid = document.createElement("video");
        vid.className = "tile-live-video";
        vid.src = p.live_url;
        vid.muted = true;
        vid.loop = true;
        vid.playsInline = true;
        vid.autoplay = true;
        const footerEl = tile.querySelector(".tile-footer");
        if (footerEl) {
          tile.insertBefore(vid, footerEl);
        } else {
          tile.appendChild(vid);
        }
        activeHoverVideo = vid;
        vid.play().catch(() => {});
      }, 220);
    });

    el.canvas.addEventListener("mouseout", (e) => {
      const tile = e.target.closest(".photo-tile");
      if (!tile || tile.contains(e.relatedTarget)) return;
      if (activeHoverTileId === tile.dataset.id) {
        clearActiveHoverVideo();
      }
    });

    let sliderRaf = 0;
    el.gridSizeSlider.addEventListener("input", () => {
      state.targetTileSize = Number(el.gridSizeSlider.value);
      if (sliderRaf) return;
      sliderRaf = window.requestAnimationFrame(() => {
        sliderRaf = 0;
        rebuildVirtualLayout();
        renderVisibleVirtualRows(true);
      });
    });

    let rafPending = false;
    el.viewport.addEventListener(
      "scroll",
      () => {
        if (!el.viewport.classList.contains("is-scrolling")) {
          el.viewport.classList.add("is-scrolling");
          clearActiveHoverVideo();
        }
        if (scrollIdleTimer) clearTimeout(scrollIdleTimer);
        scrollIdleTimer = setTimeout(() => {
          scrollIdleTimer = null;
          el.viewport.classList.remove("is-scrolling");
        }, 120);

        if (rafPending) return;
        rafPending = true;
        window.requestAnimationFrame(() => {
          rafPending = false;
          renderVisibleVirtualRows(false);
        });
      },
      { passive: true }
    );

    let resizeRaf = 0;
    window.addEventListener(
      "resize",
      () => {
        if (resizeRaf) return;
        resizeRaf = window.requestAnimationFrame(() => {
          resizeRaf = 0;
          if (state.navMode === "map") {
            state.mapInstance?.resize();
            return;
          }
          const availWidth = Math.max(320, el.viewport.clientWidth - 40);
          if (availWidth !== state.lastLayoutWidth) {
            rebuildVirtualLayout();
            renderVisibleVirtualRows(true);
          } else {
            renderVisibleVirtualRows(false);
          }
        });
      },
      { passive: true }
    );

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
      let selBytes = 0;
      for (const pid of ids) {
        selBytes += state.photoMap.get(pid)?.file_size || 0;
      }
      if (
        !window.confirm(
          `确认从磁盘永久删除选中的 ${ids.length} 张回收站照片（共 ${formatBytes(selBytes)}）？\n\n• 此操作不可恢复，将直接删除磁盘上的原始文件\n• 回收站内其余未选中的照片将保留不动`
        )
      ) {
        return;
      }
      try {
        const res = await api("/api/v1/studio/photos/remove", {
          method: "POST",
          body: { photo_ids: ids, delete_disk: true },
        });
        if (res.failed_disk_files > 0) {
          toast(`已删除 ${res.deleted_disk_files} 个文件；有 ${res.failed_disk_files} 个文件因磁盘权限未能删除`);
        } else {
          toast(`已从磁盘彻底删除 ${res.deleted_disk_files} 个文件（释放 ${formatBytes(res.freed_bytes)}）`);
        }
        clearSelection();
        await refreshBootstrap();
        await loadPhotos(false);
      } catch (err) {
        toast(err.message);
      }
    });

    el.btnEmptyTrash.addEventListener("click", async () => {
      if (state.navMode !== "trash" || !state.photos.length) return;
      const ids = state.photos.map((p) => p.id);
      if (
        !window.confirm(
          `确认清空回收站并从磁盘永久删除这 ${ids.length} 张照片（共 ${formatBytes(state.totalBytes)}）？\n\n• 此操作不可恢复，将直接删除磁盘上的原始照片文件！`
        )
      ) {
        return;
      }
      try {
        const res = await api("/api/v1/studio/photos/remove", {
          method: "POST",
          body: { photo_ids: ids, delete_disk: true },
        });
        if (res.failed_disk_files > 0) {
          toast(`已删除 ${res.deleted_disk_files} 个文件；有 ${res.failed_disk_files} 个文件因磁盘只读权限保留在回收站`);
        } else {
          toast(`回收站已清空，已从磁盘删除 ${res.deleted_disk_files} 个文件（释放 ${formatBytes(res.freed_bytes)}）`);
        }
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

    $("#btn-cancel-active-job")?.addEventListener("click", cancelActiveRunningJob);

    $("#btn-scan-unscanned")?.addEventListener("click", async () => {
      let targetFid = 0;
      if (state.navMode === "folder" && state.activeFolderId > 0) {
        targetFid = state.activeFolderId;
      } else {
        const pendingFolder = state.folders.find((f) => Number(f.unscanned_count || 0) > 0);
        targetFid = pendingFolder ? pendingFolder.id : (state.folders[0]?.id || 0);
      }
      if (!targetFid) return;
      try {
        toast("已启动照片扫描与智能分类…");
        const res = await api(`/api/v1/studio/folders/${targetFid}/scan`, { method: "POST" });
        state.activeJob = {
          job_id: res.job_id,
          job_type: "scan",
          status: "running",
          target_path: res.target_path || "",
          processed_items: 0,
          total_items: 0,
        };
        renderEngineAndJobStatus();
        await refreshBootstrap();
      } catch (err) {
        toast(err.message);
      }
    });

    // 目录导入弹窗
    $("#btn-open-add-folder").addEventListener("click", openFolderModal);
    $("#btn-empty-add-folder").addEventListener("click", openFolderModal);
    $("#btn-close-folder-modal").addEventListener("click", () => {
      abortPendingFolderRequests(false);
      el.folderModal.classList.add("hidden");
    });
    $("#btn-cancel-fs-browse")?.addEventListener("click", () => {
      if (fsBrowseAbortCtrl) {
        fsBrowseAbortCtrl.abort("user_stop");
      }
    });
    $("#btn-cancel-folder-load")?.addEventListener("click", () => {
      abortPendingFolderRequests(true);
    });
    $("#btn-fs-up").addEventListener("click", () => {
      if (state.fsParentPath) browseDirectory(state.fsParentPath);
    });

    const BROAD_SYSTEM_ROOTS = new Set(["/", "/home", "/mnt", "/media", "/run/user/1000/gvfs"]);
    $("#btn-confirm-add-folder").addEventListener("click", async () => {
      const p = el.folderPathInput.value.trim();
      if (!p) {
        toast("请输入或选择目录路径");
        return;
      }
      const normP = p.replace(/\/+$/, "") || "/";
      const isHomeRoot = /^\/home\/[^/]+$/.test(normP);
      if (BROAD_SYSTEM_ROOTS.has(normP) || isHomeRoot) {
        const ok = window.confirm(
          `您当前选中的是顶层系统/主目录「${normP}」，其中通常包含大量系统或开发工程等非相册文件。\n\n确定要直接导入整个顶层目录吗？（推荐先在上方列表中点进具体的照片文件夹再导入）`
        );
        if (!ok) return;
      }

      if (addFolderAbortCtrl) {
        addFolderAbortCtrl.abort();
      }
      const ctrl = new AbortController();
      addFolderAbortCtrl = ctrl;

      const btn = $("#btn-confirm-add-folder");
      const cancelLoadBtn = $("#btn-cancel-folder-load");
      btn.disabled = true;
      btn.textContent = "载入中…";
      cancelLoadBtn?.classList.remove("hidden");

      const safetyTimer = setTimeout(() => {
        if (addFolderAbortCtrl === ctrl) ctrl.abort("timeout");
      }, 15000);

      try {
        const res = await api("/api/v1/studio/folders", {
          method: "POST",
          body: { path: p, auto_scan: false, run_async: true },
          signal: ctrl.signal,
        });
        if (addFolderAbortCtrl !== ctrl) return;
        el.folderModal.classList.add("hidden");
        if (res.folder && res.folder.id) {
          state.navMode = "folder";
          state.activeFolderId = Number(res.folder.id);
          state.selectedTags = [];
          state.selectedPersonIds = [];
          state.activeLocationId = 0;
        }
        const cnt = res.discovery?.discovered_files ?? res.folder?.photo_count ?? 0;
        if (res.background && res.job_id) {
          state.activeJob = {
            job_id: res.job_id,
            job_type: "discover",
            status: "running",
            target_path: res.target_path || p,
            processed_items: cnt,
            total_items: 0,
          };
          renderEngineAndJobStatus();
          toast("目录文件较多，已转入后台渐进载入（已载入照片立即可看，随时可点右上角「停止」）");
        } else {
          toast(`目录已载入（共 ${cnt} 张照片立即可查看；需要分类时请点击「扫描」）`);
        }
        await refreshBootstrap();
        await loadPhotos();
      } catch (err) {
        if (ctrl.signal.aborted) {
          if (ctrl.signal.reason === "timeout") {
            toast("目录挂载响应较慢，已转后台或超时中断；可点击右上角查看或重试");
            await refreshBootstrap();
          }
          return;
        }
        toast(err.message);
      } finally {
        clearTimeout(safetyTimer);
        if (addFolderAbortCtrl === ctrl) {
          addFolderAbortCtrl = null;
        }
        cancelLoadBtn?.classList.add("hidden");
        btn.disabled = false;
        btn.textContent = "导入目录";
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
      el.lbStage?.classList.remove("is-panning");
      zoomLightboxAt(state.lightboxZoom + 0.35);
    });
    $("#lb-zoom-out").addEventListener("click", () => {
      el.lbStage?.classList.remove("is-panning");
      zoomLightboxAt(state.lightboxZoom - 0.35);
    });
    $("#lb-zoom-reset").addEventListener("click", () => {
      resetLightboxTransform();
    });

    // 滚轮围绕鼠标光标位置无极缩放
    el.lbStage.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        el.lbStage.classList.add("is-panning");
        clearTimeout(lbWheelIdleTimer);
        lbWheelIdleTimer = setTimeout(() => {
          if (!lbDragActive) el.lbStage.classList.remove("is-panning");
        }, 120);
        const factor = e.deltaY < 0 ? 1.16 : 1 / 1.16;
        zoomLightboxAt(state.lightboxZoom * factor, e.clientX, e.clientY);
      },
      { passive: false }
    );

    // 双击照片：未放大时在点击位置直接放大至 225%，已放大时双击一键复位 100%
    el.lbStage.addEventListener("dblclick", (e) => {
      if (e.target.closest(".lb-nav")) return;
      e.preventDefault();
      el.lbStage.classList.remove("is-panning");
      if (state.lightboxZoom > 1.02) {
        resetLightboxTransform();
      } else {
        zoomLightboxAt(2.25, e.clientX, e.clientY);
      }
    });

    // 放大后鼠标左键 / 触屏自由拖拽平移查看任意细节
    let lbDragActive = false;
    let lbDragPointerId = -1;
    let lbLastX = 0;
    let lbLastY = 0;

    el.lbStage.addEventListener("pointerdown", (e) => {
      if (e.button !== 0 || state.lightboxZoom <= 1.001) return;
      if (e.target.closest(".lb-nav")) return;
      e.preventDefault();
      lbDragActive = true;
      lbDragPointerId = e.pointerId;
      lbLastX = e.clientX;
      lbLastY = e.clientY;
      el.lbStage.classList.add("is-panning");
      try {
        el.lbStage.setPointerCapture(e.pointerId);
      } catch (_) {}
    });

    el.lbStage.addEventListener("pointermove", (e) => {
      if (!lbDragActive || e.pointerId !== lbDragPointerId) return;
      const dx = e.clientX - lbLastX;
      const dy = e.clientY - lbLastY;
      lbLastX = e.clientX;
      lbLastY = e.clientY;
      state.lightboxPanX += dx;
      state.lightboxPanY += dy;
      clampLightboxPan();
      applyLightboxZoom();
    });

    const endLightboxDrag = (e) => {
      if (!lbDragActive) return;
      if (e && e.pointerId !== undefined && e.pointerId !== lbDragPointerId) return;
      lbDragActive = false;
      try {
        if (lbDragPointerId >= 0) el.lbStage.releasePointerCapture(lbDragPointerId);
      } catch (_) {}
      lbDragPointerId = -1;
      el.lbStage.classList.remove("is-panning");
    };

    el.lbStage.addEventListener("pointerup", endLightboxDrag);
    el.lbStage.addEventListener("pointercancel", endLightboxDrag);
    el.lbStage.addEventListener("lostpointercapture", () => {
      lbDragActive = false;
      lbDragPointerId = -1;
      el.lbStage.classList.remove("is-panning");
    });

    $("#lb-toggle-info").addEventListener("click", (e) => {
      state.inspectorOpen = !state.inspectorOpen;
      el.lbInspector.classList.toggle("hidden", !state.inspectorOpen);
      el.lightbox.classList.toggle("no-inspector", !state.inspectorOpen);
      e.currentTarget.classList.toggle("active", state.inspectorOpen);
      clampLightboxPan();
      applyLightboxZoom();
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
          const ok = window.confirm(
            `确认从磁盘永久删除此回收站照片「${p.file_name}」？\n\n• 此操作不可恢复，将直接删除磁盘原文件\n• 回收站中其他未手动删除的照片不会受影响`
          );
          if (!ok) return;
          const res = await api("/api/v1/studio/photos/remove", {
            method: "POST",
            body: { photo_ids: [p.id], delete_disk: true },
          });
          if (res.failed_disk_files > 0) {
            toast("磁盘文件删除失败（请检查目录写权限）");
          } else {
            toast(`已从磁盘永久删除「${p.file_name}」`);
          }
        } else {
          await api("/api/v1/studio/photos/trash", {
            method: "POST",
            body: { photo_ids: [p.id] },
          });
          toast("已移入回收站（磁盘原文件未删除）");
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
        if (e.target === backdrop) {
          if (backdrop === el.folderModal) abortPendingFolderRequests(false);
          backdrop.classList.add("hidden");
        }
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
        if (!el.folderModal.classList.contains("hidden")) {
          abortPendingFolderRequests(false);
          el.folderModal.classList.add("hidden");
        }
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
