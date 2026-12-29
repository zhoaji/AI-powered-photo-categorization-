/**
 * Multi-User Authentication Portal, 3-Channel Password Recovery,
 * Personal Account & Session Security, Direct Photo Upload, and Admin User Management UI.
 */
(() => {
  "use strict";

  const $ = (sel) => document.querySelector(sel);
  const Icons = window.StudioIcons;

  const authState = {
    authEnabled: true,
    setupRequired: false,
    authenticated: false,
    user: null,
    privateLibraryPath: "",
    registrationMode: "approval",
    allowUserUpload: true,
    smtpEnabled: false,
    adminPending: null,
    pendingRecoveryKeyCallback: null,
    currentRecoveryKeyText: "",
    currentRecoveryKeyUser: "",
    selectedUploadFiles: [],
    adminUsersCache: [],
  };

  let bridge = null; // { api, toast, escapeHtml, formatBytes, onSessionReady, onSessionEnded, onLibraryMutated }

  function setError(elId, msg) {
    const node = $(elId);
    if (!node) return;
    if (!msg) {
      node.textContent = "";
      node.classList.add("hidden");
    } else {
      node.textContent = msg;
      node.classList.remove("hidden");
    }
  }

  function showAuthPortal(mode = "login") {
    document.body.classList.add("auth-locked");
    const portal = $("#auth-portal");
    portal?.classList.remove("hidden");

    const setupForm = $("#auth-pane-setup");
    const mainTabs = $("#auth-main-tabs");
    const loginForm = $("#auth-pane-login");
    const regForm = $("#auth-pane-register");
    const forgotPane = $("#auth-pane-forgot");

    setError("#setup-error-msg", "");
    setError("#login-error-msg", "");
    setError("#reg-error-msg", "");
    setError("#forgot-error-msg", "");

    if (mode === "setup") {
      setupForm?.classList.remove("hidden");
      mainTabs?.classList.add("hidden");
      loginForm?.classList.add("hidden");
      regForm?.classList.add("hidden");
      forgotPane?.classList.add("hidden");
      return;
    }

    setupForm?.classList.add("hidden");
    if (mode === "forgot") {
      mainTabs?.classList.add("hidden");
      loginForm?.classList.add("hidden");
      regForm?.classList.add("hidden");
      forgotPane?.classList.remove("hidden");
      updateForgotEmailHint();
      return;
    }

    mainTabs?.classList.remove("hidden");
    forgotPane?.classList.add("hidden");
    const isReg = mode === "register";
    document.querySelectorAll("[data-auth-tab]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.authTab === (isReg ? "register" : "login"));
    });
    loginForm?.classList.toggle("hidden", isReg);
    regForm?.classList.toggle("hidden", !isReg);
    updateRegisterModeHint();
  }

  function hideAuthPortal() {
    document.body.classList.remove("auth-locked");
    $("#auth-portal")?.classList.add("hidden");
  }

  function updateRegisterModeHint() {
    const strip = $("#register-mode-hint");
    if (!strip) return;
    if (authState.registrationMode === "open") {
      strip.textContent = "当前为开放注册模式：提交后立即激活您的独立个人图库空间，并生成专属离线恢复密钥。";
    } else if (authState.registrationMode === "invite_code") {
      strip.textContent = "当前仅限凭有效邀请码注册开通；开通后拥有完全独立的个人图库与数据空间。";
    } else {
      strip.textContent = "提交申请后将立即生成您的专属恢复密钥；待管理员审核通过后即可登录（如有邀请码填入可直接免审开通）。";
    }
  }

  function updateForgotEmailHint() {
    const hint = $("#forgot-email-hint");
    const sendBtn = $("#btn-send-email-otp");
    if (!hint) return;
    if (!authState.smtpEnabled) {
      hint.textContent = "当前本地服务器尚未启用 SMTP 发件服务，请优先使用左侧「恢复密钥重置」或「申请管理员重置」。";
      if (sendBtn) sendBtn.disabled = true;
    } else {
      hint.textContent = "向账号绑定的邮箱发送 6 位数字验证码（10 分钟有效）。";
      if (sendBtn) sendBtn.disabled = false;
    }
  }

  function showRecoveryKeyModal(recoveryKey, username, subtitle, onConfirm) {
    authState.currentRecoveryKeyText = recoveryKey;
    authState.currentRecoveryKeyUser = username || "user";
    authState.pendingRecoveryKeyCallback = onConfirm || null;
    const codeBox = $("#rk-code-box");
    const subEl = $("#rk-modal-subtitle");
    if (codeBox) codeBox.textContent = recoveryKey;
    if (subEl && subtitle) subEl.textContent = subtitle;
    $("#recovery-key-modal")?.classList.remove("hidden");
  }

  function updateSidebarAndAdminChrome() {
    const pill = $("#btn-open-account-modal");
    const uploadBtn = $("#btn-open-upload-modal");
    const usersTabBtn = $("#btn-settings-tab-users");
    const pendingDot = $("#admin-pending-dot");
    const usersBadge = $("#settings-users-badge");

    if (!authState.authEnabled || !authState.user) {
      pill?.classList.add("hidden");
      usersTabBtn?.classList.add("hidden");
      pendingDot?.classList.add("hidden");
      return;
    }

    const u = authState.user;
    pill?.classList.remove("hidden");
    const disp = u.display_name || u.username || "用户";
    const avatarEl = $("#sidebar-user-avatar");
    const nameEl = $("#sidebar-user-name");
    const roleEl = $("#sidebar-user-role");
    if (avatarEl) avatarEl.textContent = disp.slice(0, 1).toUpperCase();
    if (nameEl) nameEl.textContent = disp;
    if (roleEl) roleEl.textContent = u.role === "admin" ? "系统管理员" : "独立空间";

    const isAdmin = u.role === "admin";
    if (uploadBtn) {
      uploadBtn.classList.toggle("hidden", !(isAdmin || authState.allowUserUpload));
    }

    usersTabBtn?.classList.toggle("hidden", !isAdmin);
    const totalPending = isAdmin ? Number(authState.adminPending?.total_pending || 0) : 0;
    pendingDot?.classList.toggle("hidden", totalPending <= 0);
    if (usersBadge) {
      usersBadge.textContent = String(totalPending);
      usersBadge.classList.toggle("hidden", totalPending <= 0);
    }

    // Restrict global engine hot-swap & global VLM power button hint for non-admin users
    const vlmPowerBtn = $("#btn-toggle-vlm-power");
    const reindexBtn = $("#btn-trigger-reindex");
    if (vlmPowerBtn) vlmPowerBtn.disabled = !isAdmin;
    if (reindexBtn) reindexBtn.disabled = !isAdmin;
  }

  // ==================== 个人账户与安全弹窗 ====================
  async function openAccountModal() {
    if (!authState.user) return;
    const u = authState.user;
    $("#acc-display-name").value = u.display_name || "";
    $("#acc-email").value = u.email || "";
    $("#acc-role-badge").textContent = u.role === "admin" ? "系统管理员 (独立图库)" : "普通用户 (独立图库)";
    $("#acc-private-path").textContent = authState.privateLibraryPath || "—";
    $("#chg-old-pw").value = "";
    $("#chg-new-pw1").value = "";
    $("#chg-new-pw2").value = "";
    $("#account-modal")?.classList.remove("hidden");
    await loadMySessions();
  }

  async function loadMySessions() {
    const box = $("#account-sessions-list");
    if (!box || !bridge) return;
    try {
      const res = await bridge.api("/api/v1/auth/sessions");
      const list = res.sessions || [];
      if (!list.length) {
        box.innerHTML = `<div class="empty-mini">暂无会话记录</div>`;
        return;
      }
      box.innerHTML = list
        .map((s) => {
          const ua = bridge.escapeHtml((s.user_agent || "浏览器设备").slice(0, 56));
          const ip = bridge.escapeHtml(s.ip_addr || "本地");
          const curTag = s.is_current ? `<span class="status-chip st-active">当前设备</span>` : "";
          const kickBtn = s.is_current
            ? ""
            : `<button type="button" class="danger-outline-btn compact-tactile" data-revoke-sid="${bridge.escapeHtml(s.session_id)}">下线</button>`;
          return `
            <div class="session-item-row">
              <div>
                <div><strong>${ip}</strong> ${curTag}</div>
                <div class="admin-user-sub">${ua} · 登录于 ${bridge.escapeHtml((s.created_at || "").replace("T", " ").slice(0, 16))}</div>
              </div>
              ${kickBtn}
            </div>
          `;
        })
        .join("");

      box.querySelectorAll("[data-revoke-sid]").forEach((btn) => {
        btn.addEventListener("click", async () => {
          try {
            await bridge.api(`/api/v1/auth/sessions/${encodeURIComponent(btn.dataset.revokeSid)}`, {
              method: "DELETE",
            });
            bridge.toast("已强制下线该设备会话");
            await loadMySessions();
          } catch (err) {
            bridge.toast(err.message);
          }
        });
      });
    } catch (err) {
      box.innerHTML = `<div class="empty-mini">${bridge.escapeHtml(err.message)}</div>`;
    }
  }

  // ==================== 网页照片上传至个人独立空间 ====================
  function openUploadModal() {
    authState.selectedUploadFiles = [];
    const inp = $("#upload-files-input");
    if (inp) inp.value = "";
    $("#upload-selected-summary")?.classList.add("hidden");
    $("#upload-modal")?.classList.remove("hidden");
  }

  function updateSelectedUploadFiles(fileList) {
    authState.selectedUploadFiles = Array.from(fileList || []);
    const sumEl = $("#upload-selected-summary");
    if (!sumEl || !bridge) return;
    if (!authState.selectedUploadFiles.length) {
      sumEl.classList.add("hidden");
      return;
    }
    const totalBytes = authState.selectedUploadFiles.reduce((acc, f) => acc + (f.size || 0), 0);
    sumEl.textContent = `已选择 ${authState.selectedUploadFiles.length} 个文件（共 ${bridge.formatBytes(totalBytes)}）`;
    sumEl.classList.remove("hidden");
  }

  async function submitPhotoUpload() {
    if (!bridge) return;
    if (!authState.selectedUploadFiles.length) {
      bridge.toast("请先点击或拖拽选择需要上传的照片");
      return;
    }
    const btn = $("#btn-confirm-upload");
    const albumName = ($("#upload-album-name")?.value || "").trim();
    const autoScan = Boolean($("#upload-auto-scan")?.checked);

    const formData = new FormData();
    authState.selectedUploadFiles.forEach((f) => formData.append("files", f));
    formData.append("album_name", albumName);
    formData.append("auto_scan", autoScan ? "true" : "false");

    btn.disabled = true;
    btn.textContent = "正在上传…";
    try {
      const resp = await fetch("/api/v1/studio/upload", {
        method: "POST",
        body: formData,
      });
      const data = await resp.json().catch(() => ({ ok: false, detail: `HTTP ${resp.status}` }));
      if (!resp.ok || data.ok === false) {
        throw new Error(data.detail || "照片上传失败");
      }
      $("#upload-modal")?.classList.add("hidden");
      bridge.toast(
        autoScan
          ? `已上传 ${data.saved_files} 个文件至您的独立空间，后台正在执行 AI 智能分类`
          : `已上传 ${data.saved_files} 个文件至您的独立空间，立即可浏览`
      );
      if (bridge.onLibraryMutated) {
        await bridge.onLibraryMutated(data.folder?.id || 0);
      }
    } catch (err) {
      bridge.toast(err.message);
    } finally {
      btn.disabled = false;
      btn.textContent = "开始上传";
    }
  }

  // ==================== 管理员「用户管理」中心 ====================
  async function refreshAdminUsersPanel() {
    if (!bridge || !authState.user || authState.user.role !== "admin") return;
    try {
      const data = await bridge.api("/api/v1/admin/users");
      authState.adminUsersCache = data.users || [];
      authState.adminPending = data.pending_counts || { total_pending: 0 };
      updateSidebarAndAdminChrome();
      renderAdminPendingItems(data.users || [], data.reset_requests || []);
      renderAdminUsersTable(data.users || []);
      renderAdminSettingsAndInvites(data.settings || {}, data.invite_codes || []);
    } catch (err) {
      bridge.toast(`加载用户管理数据失败: ${err.message}`);
    }
  }

  function renderAdminPendingItems(users, resetReqs) {
    const sec = $("#admin-pending-section");
    const box = $("#admin-pending-list");
    if (!sec || !box || !bridge) return;

    const pendingUsers = users.filter((u) => u.status === "pending");
    const activeResets = resetReqs.filter((r) => r.status === "pending" || r.status === "code_issued");

    if (!pendingUsers.length && !activeResets.length) {
      sec.classList.add("hidden");
      box.innerHTML = "";
      return;
    }

    sec.classList.remove("hidden");
    const cards = [];

    for (const u of pendingUsers) {
      cards.push(`
        <div class="admin-user-card is-pending">
          <div class="admin-user-meta">
            <div class="admin-user-title-row">
              <span class="status-chip st-pending">新账号申请</span>
              <strong>${bridge.escapeHtml(u.display_name)} (@${bridge.escapeHtml(u.username)})</strong>
            </div>
            <div class="admin-user-sub">
              申请时间：${bridge.escapeHtml((u.created_at || "").replace("T", " ").slice(0, 16))}
              ${u.apply_note ? ` · 备注：${bridge.escapeHtml(u.apply_note)}` : ""}
            </div>
          </div>
          <div class="admin-user-actions">
            <button type="button" class="tactile-btn btn-blue compact-tactile" data-approve-uid="${bridge.escapeHtml(u.user_id)}">批准开通</button>
            <button type="button" class="secondary-btn compact-tactile" data-edit-uid="${bridge.escapeHtml(u.user_id)}">配置目录并开通</button>
            <button type="button" class="danger-outline-btn compact-tactile" data-reject-uid="${bridge.escapeHtml(u.user_id)}">驳回删除</button>
          </div>
        </div>
      `);
    }

    for (const rq of activeResets) {
      const isIssued = rq.status === "code_issued";
      cards.push(`
        <div class="admin-user-card is-pending">
          <div class="admin-user-meta">
            <div class="admin-user-title-row">
              <span class="status-chip st-pending">${isIssued ? "已签发重置码" : "忘记密码申请"}</span>
              <strong>${bridge.escapeHtml(rq.display_name)} (@${bridge.escapeHtml(rq.username)})</strong>
            </div>
            <div class="admin-user-sub">
              提交时间：${bridge.escapeHtml((rq.updated_at || "").replace("T", " ").slice(0, 16))}
              ${rq.request_note ? ` · 说明：${bridge.escapeHtml(rq.request_note)}` : ""}
            </div>
          </div>
          <div class="admin-user-actions">
            <button type="button" class="tactile-btn btn-blue compact-tactile" data-approve-reset="${rq.id}">
              ${isIssued ? "重新签发重置码" : "签发 15 分钟重置码"}
            </button>
            <button type="button" class="danger-outline-btn compact-tactile" data-reject-reset="${rq.id}">驳回</button>
          </div>
        </div>
      `);
    }

    box.innerHTML = cards.join("");

    box.querySelectorAll("[data-approve-uid]").forEach((b) => {
      b.addEventListener("click", async () => {
        try {
          await bridge.api(`/api/v1/admin/users/${encodeURIComponent(b.dataset.approveUid)}`, {
            method: "PATCH",
            body: { status: "active" },
          });
          bridge.toast("账号已批准激活，已为其初始化独立个人空间");
          await refreshAdminUsersPanel();
        } catch (err) {
          bridge.toast(err.message);
        }
      });
    });

    box.querySelectorAll("[data-edit-uid]").forEach((b) => {
      b.addEventListener("click", () => {
        const u = authState.adminUsersCache.find((x) => x.user_id === b.dataset.editUid);
        if (u) openAdminUserEditModal({ ...u, status: "active" });
      });
    });

    box.querySelectorAll("[data-reject-uid]").forEach((b) => {
      b.addEventListener("click", async () => {
        if (!window.confirm("确认驳回并删除该账号申请？")) return;
        try {
          await bridge.api(`/api/v1/admin/users/${encodeURIComponent(b.dataset.rejectUid)}`, {
            method: "DELETE",
          });
          bridge.toast("已驳回该账号申请");
          await refreshAdminUsersPanel();
        } catch (err) {
          bridge.toast(err.message);
        }
      });
    });

    box.querySelectorAll("[data-approve-reset]").forEach((b) => {
      b.addEventListener("click", async () => {
        try {
          const res = await bridge.api(`/api/v1/admin/reset-requests/${b.dataset.approveReset}/approve`, {
            method: "POST",
          });
          showRecoveryKeyModal(
            res.reset_code,
            res.username,
            `请将此 8 位一次性重置码告知用户 @${res.username}（15 分钟内有效，用户在「忘记密码 → 第二步」输入即可自行设新密码）`
          );
          await refreshAdminUsersPanel();
        } catch (err) {
          bridge.toast(err.message);
        }
      });
    });

    box.querySelectorAll("[data-reject-reset]").forEach((b) => {
      b.addEventListener("click", async () => {
        try {
          await bridge.api(`/api/v1/admin/reset-requests/${b.dataset.rejectReset}/reject`, {
            method: "POST",
          });
          bridge.toast("已驳回密码重置申请");
          await refreshAdminUsersPanel();
        } catch (err) {
          bridge.toast(err.message);
        }
      });
    });
  }

  function renderAdminUsersTable(users) {
    const box = $("#admin-users-list");
    if (!box || !bridge) return;
    if (!users.length) {
      box.innerHTML = `<div class="empty-mini">暂无用户</div>`;
      return;
    }

    const stLabels = { active: "正常", pending: "待审核", disabled: "已停用" };
    box.innerHTML = users
      .map((u) => {
        const isSelf = authState.user && u.user_id === authState.user.user_id;
        const st = u.library_stats || { total_photos: 0, total_bytes: 0, folders_count: 0 };
        const rootsDesc =
          u.allowed_roots && u.allowed_roots.includes("*")
            ? "全部宿主机/NAS 目录 (*)"
            : u.allowed_roots && u.allowed_roots.length
            ? `个人空间 + ${u.allowed_roots.length} 个授权目录`
            : "仅个人独立私有空间";

        const toggleBtn = isSelf
          ? ""
          : u.status === "active"
          ? `<button type="button" class="secondary-btn compact-tactile" data-toggle-uid="${bridge.escapeHtml(u.user_id)}" data-next-st="disabled">停用</button>`
          : `<button type="button" class="tactile-btn btn-blue compact-tactile" data-toggle-uid="${bridge.escapeHtml(u.user_id)}" data-next-st="active">启用</button>`;

        const delBtn = isSelf
          ? ""
          : `<button type="button" class="danger-outline-btn compact-tactile" data-del-uid="${bridge.escapeHtml(u.user_id)}" data-del-name="${bridge.escapeHtml(u.username)}">删除</button>`;

        return `
          <div class="admin-user-card">
            <div class="admin-user-meta">
              <div class="admin-user-title-row">
                <strong>${bridge.escapeHtml(u.display_name)}</strong>
                <span class="admin-user-sub">@${bridge.escapeHtml(u.username)}${isSelf ? " (当前)" : ""}</span>
                <span class="role-chip ${u.role === "admin" ? "is-admin" : "is-user"}">${u.role === "admin" ? "管理员" : "普通用户"}</span>
                <span class="status-chip st-${bridge.escapeHtml(u.status)}">${stLabels[u.status] || u.status}</span>
              </div>
              <div class="admin-user-sub">
                独立图库：${st.total_photos} 张 (${bridge.formatBytes(st.total_bytes)}) · 目录权限：${bridge.escapeHtml(rootsDesc)}
              </div>
            </div>
            <div class="admin-user-actions">
              <button type="button" class="secondary-btn compact-tactile" data-admin-edit="${bridge.escapeHtml(u.user_id)}">权限/改密</button>
              ${toggleBtn}
              ${delBtn}
            </div>
          </div>
        `;
      })
      .join("");

    box.querySelectorAll("[data-admin-edit]").forEach((b) => {
      b.addEventListener("click", () => {
        const u = authState.adminUsersCache.find((x) => x.user_id === b.dataset.adminEdit);
        if (u) openAdminUserEditModal(u);
      });
    });

    box.querySelectorAll("[data-toggle-uid]").forEach((b) => {
      b.addEventListener("click", async () => {
        try {
          await bridge.api(`/api/v1/admin/users/${encodeURIComponent(b.dataset.toggleUid)}`, {
            method: "PATCH",
            body: { status: b.dataset.nextSt },
          });
          bridge.toast(b.dataset.nextSt === "active" ? "账号已启用" : "账号已停用并强制下线其活跃会话");
          await refreshAdminUsersPanel();
        } catch (err) {
          bridge.toast(err.message);
        }
      });
    });

    box.querySelectorAll("[data-del-uid]").forEach((b) => {
      b.addEventListener("click", async () => {
        const uname = b.dataset.delName;
        const ok = window.confirm(
          `确认删除用户 @${uname} 及其独立图库数据库与缓存？\n（该操作不可撤销）`
        );
        if (!ok) return;
        const delFiles = window.confirm(
          `是否同时删除 @${uname} 个人私有目录 (library/) 中上传的原照片文件？\n点击「确定」一并删除私有原文件，点击「取消」仅删除账号与数据库索引。`
        );
        try {
          await bridge.api(
            `/api/v1/admin/users/${encodeURIComponent(b.dataset.delUid)}?delete_private_library=${delFiles}`,
            { method: "DELETE" }
          );
          bridge.toast(`已删除用户 @${uname}`);
          await refreshAdminUsersPanel();
        } catch (err) {
          bridge.toast(err.message);
        }
      });
    });
  }

  function renderAdminSettingsAndInvites(settings, invites) {
    const modeSel = $("#admin-reg-mode-select");
    const upChk = $("#admin-chk-allow-upload");
    if (modeSel && settings.registration_mode) modeSel.value = settings.registration_mode;
    if (upChk) upChk.checked = Boolean(settings.allow_user_upload ?? true);

    const smtp = settings.smtp || {};
    if ($("#smtp-enabled")) $("#smtp-enabled").checked = Boolean(smtp.enabled);
    if ($("#smtp-host")) $("#smtp-host").value = smtp.host || "";
    if ($("#smtp-port")) $("#smtp-port").value = smtp.port || 465;
    if ($("#smtp-user")) $("#smtp-user").value = smtp.username || "";
    if ($("#smtp-pass")) $("#smtp-pass").value = smtp.password || "";
    if ($("#smtp-from")) $("#smtp-from").value = smtp.from_email || "";
    if ($("#smtp-ssl")) $("#smtp-ssl").checked = Boolean(smtp.use_ssl ?? true);

    const invBox = $("#admin-invites-list");
    if (!invBox || !bridge) return;
    if (!invites.length) {
      invBox.innerHTML = `<span class="empty-mini">暂无邀请码</span>`;
      return;
    }
    invBox.innerHTML = invites
      .map(
        (inv) => `
        <span class="facet-pill" style="cursor:default;">
          <strong style="user-select:all;">${bridge.escapeHtml(inv.code)}</strong>
          <span>(${inv.used_count}/${inv.max_uses}${inv.note ? ` · ${bridge.escapeHtml(inv.note)}` : ""})</span>
          <button type="button" class="mini-link-btn" data-del-inv="${bridge.escapeHtml(inv.code)}" title="删除邀请码">×</button>
        </span>
      `
      )
      .join("");

    invBox.querySelectorAll("[data-del-inv]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        try {
          await bridge.api(`/api/v1/admin/invites/${encodeURIComponent(btn.dataset.delInv)}`, {
            method: "DELETE",
          });
          await refreshAdminUsersPanel();
        } catch (err) {
          bridge.toast(err.message);
        }
      });
    });
  }

  function openAdminUserEditModal(userObj = null) {
    const isCreate = !userObj;
    $("#adm-edit-uid").value = isCreate ? "" : userObj.user_id;
    $("#admin-edit-user-title").textContent = isCreate ? "新增用户账号" : `管理用户 @${userObj.username}`;
    $("#adm-edit-username").value = isCreate ? "" : userObj.username;
    $("#adm-edit-username").disabled = !isCreate;
    $("#adm-edit-disp").value = isCreate ? "" : userObj.display_name || "";
    $("#adm-edit-role").value = isCreate ? "user" : userObj.role || "user";
    $("#adm-edit-status").value = isCreate ? "active" : userObj.status || "active";
    $("#adm-edit-pw").value = "";
    $("#adm-edit-pw").required = isCreate;
    $("#adm-pw-hint").textContent = isCreate ? "(必填，至少 6 位)" : "(留空代表不重置密码)";
    $("#adm-edit-roots").value = isCreate ? "" : (userObj.allowed_roots || []).join("\n");
    $("#adm-edit-can-del-disk").checked = isCreate ? false : Boolean(userObj.can_delete_disk);
    $("#admin-user-edit-modal")?.classList.remove("hidden");
  }

  // ==================== 事件绑定 ====================
  function bindAuthEvents() {
    // 认证门户主题切换
    $("#btn-auth-toggle-theme")?.addEventListener("click", () => {
      $("#btn-toggle-theme")?.click();
      const isDark = document.documentElement.getAttribute("data-theme") === "dark";
      const iconNode = $("#auth-theme-icon");
      if (iconNode) iconNode.innerHTML = Icons.svg(isDark ? "moon" : "sun", 15);
    });

    // 登录 / 申请账号 Tab 切换
    document.querySelectorAll("[data-auth-tab]").forEach((btn) => {
      btn.addEventListener("click", () => showAuthPortal(btn.dataset.authTab));
    });

    // 跳转忘记密码 / 返回登录
    $("#btn-goto-forgot")?.addEventListener("click", () => showAuthPortal("forgot"));
    $("#btn-back-to-login")?.addEventListener("click", () => showAuthPortal("login"));

    // 忘记密码三通道子页签切换
    document.querySelectorAll("[data-forgot-tab]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const key = btn.dataset.forgotTab;
        document.querySelectorAll("[data-forgot-tab]").forEach((b) => b.classList.toggle("active", b === btn));
        $("#forgot-sub-rk")?.classList.toggle("hidden", key !== "rk");
        $("#forgot-sub-admin")?.classList.toggle("hidden", key !== "admin");
        $("#forgot-sub-email")?.classList.toggle("hidden", key !== "email");
        setError("#forgot-error-msg", "");
      });
    });

    // 1. 首次运行初始化管理员提交
    $("#auth-pane-setup")?.addEventListener("submit", async (e) => {
      e.preventDefault();
      setError("#setup-error-msg", "");
      const username = $("#setup-username").value.trim();
      const display_name = $("#setup-display-name").value.trim();
      const email = $("#setup-email").value.trim();
      const pw1 = $("#setup-password").value;
      const pw2 = $("#setup-password2").value;
      if (pw1 !== pw2) {
        setError("#setup-error-msg", "两次输入的管理员密码不一致");
        return;
      }
      try {
        const res = await bridge.api("/api/v1/auth/setup", {
          method: "POST",
          body: { username, password: pw1, display_name, email },
        });
        authState.setupRequired = false;
        authState.authenticated = true;
        authState.user = res.user;
        hideAuthPortal();
        updateSidebarAndAdminChrome();
        showRecoveryKeyModal(
          res.recovery_key,
          res.user.username,
          res.migration?.migrated
            ? "管理员已创建，且原有历史图库已无损迁移至您的独立空间！请复制或下载以下离线恢复密钥："
            : "管理员已创建！请复制或下载以下离线恢复密钥（忘记密码时可离线自助重置）：",
          async () => {
            if (bridge.onSessionReady) await bridge.onSessionReady();
          }
        );
      } catch (err) {
        setError("#setup-error-msg", err.message);
      }
    });

    // 2. 账号登录提交
    $("#auth-pane-login")?.addEventListener("submit", async (e) => {
      e.preventDefault();
      setError("#login-error-msg", "");
      const username = $("#login-username").value.trim();
      const password = $("#login-password").value;
      const remember_me = Boolean($("#login-remember").checked);
      try {
        const res = await bridge.api("/api/v1/auth/login", {
          method: "POST",
          body: { username, password, remember_me },
        });
        authState.authenticated = true;
        authState.user = res.user;
        $("#login-password").value = "";
        hideAuthPortal();
        updateSidebarAndAdminChrome();
        bridge.toast(`欢迎回来，${res.user.display_name || res.user.username}`);
        if (bridge.onSessionReady) await bridge.onSessionReady();
      } catch (err) {
        setError("#login-error-msg", err.message);
      }
    });

    // 3. 申请账号提交
    $("#auth-pane-register")?.addEventListener("submit", async (e) => {
      e.preventDefault();
      setError("#reg-error-msg", "");
      const username = $("#reg-username").value.trim();
      const display_name = $("#reg-display-name").value.trim();
      const pw1 = $("#reg-password").value;
      const pw2 = $("#reg-password2").value;
      const email = $("#reg-email").value.trim();
      const invite_code = $("#reg-invite-code").value.trim();
      const apply_note = $("#reg-note").value.trim();

      if (pw1 !== pw2) {
        setError("#reg-error-msg", "两次输入的密码不一致");
        return;
      }

      try {
        const res = await bridge.api("/api/v1/auth/register", {
          method: "POST",
          body: { username, password: pw1, display_name, email, invite_code, apply_note },
        });
        $("#reg-password").value = "";
        $("#reg-password2").value = "";

        if (res.active_immediately) {
          authState.authenticated = true;
          authState.user = res.user;
          hideAuthPortal();
          updateSidebarAndAdminChrome();
          showRecoveryKeyModal(
            res.recovery_key,
            res.user.username,
            "账号已开通！请务必保存您的个人离线恢复密钥（用于忘记密码时自助找回）：",
            async () => {
              if (bridge.onSessionReady) await bridge.onSessionReady();
            }
          );
        } else {
          showRecoveryKeyModal(
            res.recovery_key,
            res.user.username,
            "账号申请已提交！请先保存好您的个人恢复密钥；待管理员在后台审核通过后即可直接登录：",
            () => {
              showAuthPortal("login");
              $("#login-username").value = res.user.username;
              bridge.toast("申请已提交，等待管理员审核");
            }
          );
        }
      } catch (err) {
        setError("#reg-error-msg", err.message);
      }
    });

    // 4A. 忘记密码 - 通道 1：恢复密钥重置
    $("#forgot-sub-rk")?.addEventListener("submit", async (e) => {
      e.preventDefault();
      setError("#forgot-error-msg", "");
      const username = $("#fg-rk-username").value.trim();
      const recovery_key = $("#fg-rk-key").value.trim();
      const pw1 = $("#fg-rk-pw1").value;
      const pw2 = $("#fg-rk-pw2").value;
      if (pw1 !== pw2) {
        setError("#forgot-error-msg", "两次输入的新密码不一致");
        return;
      }
      try {
        const res = await bridge.api("/api/v1/auth/forgot/recovery-key", {
          method: "POST",
          body: { username, recovery_key, new_password: pw1 },
        });
        $("#fg-rk-key").value = "";
        $("#fg-rk-pw1").value = "";
        $("#fg-rk-pw2").value = "";
        showRecoveryKeyModal(
          res.new_recovery_key,
          res.user.username,
          "密码重置成功！原恢复密钥已自动轮换作废，请保存好为您生成的全新恢复密钥：",
          () => {
            showAuthPortal("login");
            $("#login-username").value = res.user.username;
            bridge.toast("密码已重置，请使用新密码登录");
          }
        );
      } catch (err) {
        setError("#forgot-error-msg", err.message);
      }
    });

    // 4B. 忘记密码 - 通道 2：向管理员申请重置 + 核销 8 位重置码
    $("#form-forgot-req-admin")?.addEventListener("submit", async (e) => {
      e.preventDefault();
      setError("#forgot-error-msg", "");
      const username = $("#fg-adm-username").value.trim();
      const request_note = $("#fg-adm-note").value.trim();
      try {
        await bridge.api("/api/v1/auth/forgot/request-admin", {
          method: "POST",
          body: { username, request_note },
        });
        $("#fg-code-username").value = username;
        bridge.toast("重置申请已提交！请联系管理员在「用户管理」中批准并获取 8 位一次性重置码");
      } catch (err) {
        setError("#forgot-error-msg", err.message);
      }
    });

    $("#form-forgot-redeem-admin")?.addEventListener("submit", async (e) => {
      e.preventDefault();
      setError("#forgot-error-msg", "");
      const username = $("#fg-code-username").value.trim();
      const reset_code = $("#fg-code-val").value.trim();
      const pw1 = $("#fg-code-pw1").value;
      const pw2 = $("#fg-code-pw2").value;
      if (pw1 !== pw2) {
        setError("#forgot-error-msg", "两次输入的新密码不一致");
        return;
      }
      try {
        const res = await bridge.api("/api/v1/auth/forgot/confirm-code", {
          method: "POST",
          body: { username, reset_code, new_password: pw1 },
        });
        $("#fg-code-val").value = "";
        $("#fg-code-pw1").value = "";
        $("#fg-code-pw2").value = "";
        showAuthPortal("login");
        $("#login-username").value = res.user.username;
        bridge.toast("密码已成功重置，请使用新密码登录");
      } catch (err) {
        setError("#forgot-error-msg", err.message);
      }
    });

    // 4C. 忘记密码 - 通道 3：SMTP 邮箱验证码
    $("#btn-send-email-otp")?.addEventListener("click", async () => {
      setError("#forgot-error-msg", "");
      const username = $("#fg-em-username").value.trim();
      if (!username) {
        setError("#forgot-error-msg", "请先输入用户名");
        return;
      }
      const btn = $("#btn-send-email-otp");
      btn.disabled = true;
      try {
        const res = await bridge.api("/api/v1/auth/forgot/send-email-otp", {
          method: "POST",
          body: { username },
        });
        bridge.toast(`验证码已发送至 ${res.masked_email}`);
      } catch (err) {
        setError("#forgot-error-msg", err.message);
      } finally {
        setTimeout(() => {
          btn.disabled = !authState.smtpEnabled;
        }, 5000);
      }
    });

    $("#forgot-sub-email")?.addEventListener("submit", async (e) => {
      e.preventDefault();
      setError("#forgot-error-msg", "");
      const username = $("#fg-em-username").value.trim();
      const reset_code = $("#fg-em-code").value.trim();
      const pw1 = $("#fg-em-pw1").value;
      const pw2 = $("#fg-em-pw2").value;
      if (pw1 !== pw2) {
        setError("#forgot-error-msg", "两次输入的新密码不一致");
        return;
      }
      try {
        const res = await bridge.api("/api/v1/auth/forgot/confirm-code", {
          method: "POST",
          body: { username, reset_code, new_password: pw1 },
        });
        showAuthPortal("login");
        $("#login-username").value = res.user.username;
        bridge.toast("密码已成功重置，请使用新密码登录");
      } catch (err) {
        setError("#forgot-error-msg", err.message);
      }
    });

    // 恢复密钥保存弹窗操作
    $("#btn-copy-rk")?.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(authState.currentRecoveryKeyText);
        bridge?.toast("已复制到剪贴板");
      } catch (_) {
        bridge?.toast("请直接选中上方密钥文本按 Ctrl+C 复制");
      }
    });

    $("#btn-download-rk")?.addEventListener("click", () => {
      const content = [
        "NAS Photo Studio · 账号恢复凭证",
        `用户名: ${authState.currentRecoveryKeyUser}`,
        `恢复密钥 / 重置码: ${authState.currentRecoveryKeyText}`,
        `生成时间: ${new Date().toLocaleString()}`,
        "说明: 忘记登录密码时，可在登录页点击「忘记密码」凭此密钥离线重置密码，请妥善保管。",
      ].join("\n");
      const blob = new Blob([content], { type: "text/plain;charset=utf-8" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `photo_studio_recovery_${authState.currentRecoveryKeyUser}.txt`;
      a.click();
      URL.revokeObjectURL(url);
    });

    $("#btn-confirm-rk-saved")?.addEventListener("click", async () => {
      $("#recovery-key-modal")?.classList.add("hidden");
      const cb = authState.pendingRecoveryKeyCallback;
      authState.pendingRecoveryKeyCallback = null;
      if (cb) await cb();
    });

    // 个人账户中心弹窗
    $("#btn-open-account-modal")?.addEventListener("click", openAccountModal);
    $("#btn-close-account-modal")?.addEventListener("click", () => $("#account-modal")?.classList.add("hidden"));
    $("#btn-done-account-modal")?.addEventListener("click", () => $("#account-modal")?.classList.add("hidden"));

    $("#form-account-profile")?.addEventListener("submit", async (e) => {
      e.preventDefault();
      try {
        const res = await bridge.api("/api/v1/auth/profile", {
          method: "PATCH",
          body: {
            display_name: $("#acc-display-name").value.trim(),
            email: $("#acc-email").value.trim(),
          },
        });
        authState.user = res.user;
        updateSidebarAndAdminChrome();
        bridge.toast("个人资料已更新");
      } catch (err) {
        bridge.toast(err.message);
      }
    });

    $("#form-change-password")?.addEventListener("submit", async (e) => {
      e.preventDefault();
      const old_password = $("#chg-old-pw").value;
      const pw1 = $("#chg-new-pw1").value;
      const pw2 = $("#chg-new-pw2").value;
      if (pw1 !== pw2) {
        bridge.toast("两次输入的新密码不一致");
        return;
      }
      try {
        const res = await bridge.api("/api/v1/auth/password/change", {
          method: "POST",
          body: { old_password, new_password: pw1 },
        });
        $("#chg-old-pw").value = "";
        $("#chg-new-pw1").value = "";
        $("#chg-new-pw2").value = "";
        bridge.toast(`密码修改成功（已自动下线 ${res.revoked_other_sessions || 0} 个其他设备会话）`);
        await loadMySessions();
      } catch (err) {
        bridge.toast(err.message);
      }
    });

    $("#btn-rotate-rk")?.addEventListener("click", async () => {
      const curPw = window.prompt("请输入当前登录密码以重新生成离线恢复密钥（原恢复密钥将立即作废）：");
      if (!curPw) return;
      try {
        const res = await bridge.api("/api/v1/auth/recovery-key/rotate", {
          method: "POST",
          body: { current_password: curPw },
        });
        showRecoveryKeyModal(
          res.recovery_key,
          authState.user?.username,
          "您的离线恢复密钥已更新（旧密钥已失效），请妥善保存新密钥："
        );
      } catch (err) {
        bridge.toast(err.message);
      }
    });

    $("#btn-logout-account")?.addEventListener("click", async () => {
      try {
        await bridge.api("/api/v1/auth/logout", { method: "POST" });
      } catch (_) {}
      $("#account-modal")?.classList.add("hidden");
      $("#reanalyze-modal")?.classList.add("hidden");
      authState.authenticated = false;
      authState.user = null;
      if (bridge.onSessionEnded) bridge.onSessionEnded();
      await syncAuthStatus();
    });

    // 网页上传照片弹窗
    $("#btn-open-upload-modal")?.addEventListener("click", openUploadModal);
    $("#btn-close-upload-modal")?.addEventListener("click", () => $("#upload-modal")?.classList.add("hidden"));
    $("#btn-cancel-upload")?.addEventListener("click", () => $("#upload-modal")?.classList.add("hidden"));
    $("#btn-confirm-upload")?.addEventListener("click", submitPhotoUpload);

    const dropzone = $("#upload-dropzone");
    const fileInp = $("#upload-files-input");
    dropzone?.addEventListener("click", () => fileInp?.click());
    fileInp?.addEventListener("change", () => updateSelectedUploadFiles(fileInp.files));
    dropzone?.addEventListener("dragover", (e) => {
      e.preventDefault();
      dropzone.classList.add("is-dragover");
    });
    dropzone?.addEventListener("dragleave", () => dropzone.classList.remove("is-dragover"));
    dropzone?.addEventListener("drop", (e) => {
      e.preventDefault();
      dropzone.classList.remove("is-dragover");
      if (e.dataTransfer?.files?.length) {
        updateSelectedUploadFiles(e.dataTransfer.files);
      }
    });

    // 管理员用户管理标签页加载与操作
    $("#btn-settings-tab-users")?.addEventListener("click", refreshAdminUsersPanel);
    $("#btn-reanalyze-menu")?.addEventListener("click", () => {
      if (authState.user?.role === "admin" && Number(authState.adminPending?.total_pending || 0) > 0) {
        $("#btn-settings-tab-users")?.click();
      } else if ($("#stab-users")?.classList.contains("active")) {
        refreshAdminUsersPanel();
      }
    });
    $("#btn-admin-refresh-users")?.addEventListener("click", refreshAdminUsersPanel);
    $("#btn-admin-open-create-user")?.addEventListener("click", () => openAdminUserEditModal(null));
    $("#btn-close-admin-user-modal")?.addEventListener("click", () => $("#admin-user-edit-modal")?.classList.add("hidden"));
    $("#btn-cancel-admin-user-modal")?.addEventListener("click", () => $("#admin-user-edit-modal")?.classList.add("hidden"));

    $("#form-admin-user-edit")?.addEventListener("submit", async (e) => {
      e.preventDefault();
      const uid = $("#adm-edit-uid").value.trim();
      const display_name = $("#adm-edit-disp").value.trim();
      const role = $("#adm-edit-role").value;
      const status = $("#adm-edit-status").value;
      const pw = $("#adm-edit-pw").value;
      const allowed_roots = $("#adm-edit-roots")
        .value.split("\n")
        .map((s) => s.trim())
        .filter(Boolean);
      const can_delete_disk = Boolean($("#adm-edit-can-del-disk").checked);

      try {
        if (!uid) {
          const username = $("#adm-edit-username").value.trim();
          const res = await bridge.api("/api/v1/admin/users", {
            method: "POST",
            body: {
              username,
              password: pw,
              display_name,
              role,
              allowed_roots,
              can_delete_disk,
            },
          });
          $("#admin-user-edit-modal")?.classList.add("hidden");
          await refreshAdminUsersPanel();
          showRecoveryKeyModal(
            res.recovery_key,
            res.user.username,
            `用户 @${res.user.username} 已创建并激活独立空间，可将以下离线恢复密钥交予该用户保管：`
          );
        } else {
          const body = { display_name, role, status, allowed_roots, can_delete_disk };
          if (pw) body.reset_password = pw;
          await bridge.api(`/api/v1/admin/users/${encodeURIComponent(uid)}`, {
            method: "PATCH",
            body,
          });
          $("#admin-user-edit-modal")?.classList.add("hidden");
          bridge.toast("用户配置与权限已保存");
          await refreshAdminUsersPanel();
        }
      } catch (err) {
        bridge.toast(err.message);
      }
    });

    $("#admin-reg-mode-select")?.addEventListener("change", async (e) => {
      try {
        await bridge.api("/api/v1/admin/auth-settings", {
          method: "PUT",
          body: { registration_mode: e.target.value },
        });
        authState.registrationMode = e.target.value;
        bridge.toast("注册准入策略已更新");
      } catch (err) {
        bridge.toast(err.message);
      }
    });

    $("#admin-chk-allow-upload")?.addEventListener("change", async (e) => {
      try {
        await bridge.api("/api/v1/admin/auth-settings", {
          method: "PUT",
          body: { allow_user_upload: Boolean(e.target.checked) },
        });
        authState.allowUserUpload = Boolean(e.target.checked);
        bridge.toast("普通用户网页上传策略已更新");
      } catch (err) {
        bridge.toast(err.message);
      }
    });

    $("#btn-admin-create-invite")?.addEventListener("click", async () => {
      const max_uses = Number($("#admin-invite-uses")?.value || 1);
      const note = ($("#admin-invite-note")?.value || "").trim();
      try {
        const res = await bridge.api("/api/v1/admin/invites", {
          method: "POST",
          body: { max_uses, ttl_days: 14, note },
        });
        if ($("#admin-invite-note")) $("#admin-invite-note").value = "";
        bridge.toast(`邀请码已生成：${res.invite.code}`);
        await refreshAdminUsersPanel();
      } catch (err) {
        bridge.toast(err.message);
      }
    });

    $("#btn-admin-save-smtp")?.addEventListener("click", async () => {
      try {
        const smtp = {
          enabled: Boolean($("#smtp-enabled")?.checked),
          host: ($("#smtp-host")?.value || "").trim(),
          port: Number($("#smtp-port")?.value || 465),
          username: ($("#smtp-user")?.value || "").trim(),
          password: $("#smtp-pass")?.value || "",
          from_email: ($("#smtp-from")?.value || "").trim(),
          use_ssl: Boolean($("#smtp-ssl")?.checked),
        };
        await bridge.api("/api/v1/admin/auth-settings", {
          method: "PUT",
          body: { smtp },
        });
        authState.smtpEnabled = smtp.enabled;
        bridge.toast("SMTP 邮件找回配置已保存");
      } catch (err) {
        bridge.toast(err.message);
      }
    });
  }

  async function syncAuthStatus() {
    const resp = await fetch("/api/v1/auth/status");
    const st = await resp.json();
    authState.authEnabled = Boolean(st.auth_enabled);
    authState.setupRequired = Boolean(st.setup_required);
    authState.authenticated = Boolean(st.authenticated);
    authState.user = st.user || null;
    authState.privateLibraryPath = st.private_library_path || "";
    authState.registrationMode = st.registration_mode || "approval";
    authState.allowUserUpload = Boolean(st.allow_user_upload ?? true);
    authState.smtpEnabled = Boolean(st.smtp_enabled);
    authState.adminPending = st.admin_pending || null;

    if (!authState.authEnabled) {
      hideAuthPortal();
      updateSidebarAndAdminChrome();
      return true;
    }

    if (authState.setupRequired) {
      showAuthPortal("setup");
      return false;
    }

    if (!authState.authenticated) {
      showAuthPortal("login");
      return false;
    }

    hideAuthPortal();
    updateSidebarAndAdminChrome();
    return true;
  }

  window.StudioAuth = {
    async init(appBridge) {
      bridge = appBridge;
      Icons.hydrate($("#auth-portal") || document);
      bindAuthEvents();
      const ready = await syncAuthStatus();
      if (ready && bridge.onSessionReady) {
        await bridge.onSessionReady();
      }
    },

    syncBootstrap(bootData) {
      if (!bootData) return;
      if (bootData.user) authState.user = bootData.user;
      if (bootData.private_library_path) authState.privateLibraryPath = bootData.private_library_path;
      if (typeof bootData.allow_user_upload === "boolean") {
        authState.allowUserUpload = bootData.allow_user_upload;
      }
      if (bootData.admin_pending !== undefined) {
        authState.adminPending = bootData.admin_pending;
      }
      updateSidebarAndAdminChrome();
    },

    handleSessionExpired() {
      if (!authState.authEnabled || !authState.authenticated) return;
      authState.authenticated = false;
      authState.user = null;
      if (bridge?.onSessionEnded) bridge.onSessionEnded();
      showAuthPortal("login");
      bridge?.toast("登录会话已过期，请重新登录");
    },
  };
})();
