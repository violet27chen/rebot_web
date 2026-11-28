/* 日志与命令：全局状态、终端日志、Loss 指标 */
(async function () {
  "use strict";
  var A = window.APP;
  await A.init({ active: "logs", title: "日志与命令", subtitle: "真实终端输出与训练指标" });
  A.attachLogPanel(A.el("logPanel"));

  var series=A.lossSeries(600);
  var activeLossSource = "local"; // 检测到远程训练运行后自动切换
  var remoteCurveMode = "all";
  var remoteLossData = null;
  var remoteTimer = null;
  var remoteSyncBusy = false;
  var remoteWasRunning = false;
  var remoteRunId = "";

  async function syncRemoteMetrics() {
    if (remoteSyncBusy) return;
    remoteSyncBusy = true;
    try {
      var res = await A.api.get("/api/train/remote-metrics");
      if (res && res.ok) {
        remoteLossData = res;
        var badge = A.el("lossRemoteBadge");
        if (badge) {
          badge.style.display = res.running ? "inline-block" : "none";
          if (res.running) {
            badge.className = "badge ok";
            badge.textContent = "远程运行中 · " + (res.server || "172.16.221.13") +
              (res.run_name ? " · " + res.run_name : "");
          }
        }
        draw();
      }
    } catch (e) {
      remoteLossData = {
        ok: false,
        running: false,
        available: false,
        summary: "无法连接远程训练服务器，已切换本地曲线"
      };
      draw();
    } finally {
      remoteSyncBusy = false;
    }
  }

  var modalMask = null;
  var modalScrollTargets = null;

  function modalHost() {
    try {
      if (window.parent && window.parent !== window && window.parent.document) {
        return { doc: window.parent.document, win: window.parent };
      }
    } catch (e) {
      // Cross-origin embed falls back to the current document.
    }
    return { doc: document, win: window };
  }

  function lockModalScroll(hostDoc) {
    if (modalScrollTargets) return;
    var docs = hostDoc === document ? [document] : [hostDoc, document];
    modalScrollTargets = docs.map(function (doc) {
      var html = doc.documentElement, body = doc.body;
      return {
        html: html, body: body,
        htmlOverflow: html.style.overflow,
        bodyOverflow: body.style.overflow,
        bodyTouch: body.style.touchAction
      };
    });
    modalScrollTargets.forEach(function (target) {
      target.html.classList.add("loss-modal-open");
      target.body.classList.add("loss-modal-open");
      target.html.style.overflow = "hidden";
      target.body.style.overflow = "hidden";
      target.body.style.touchAction = "none";
    });
  }

  function unlockModalScroll() {
    if (!modalScrollTargets) return;
    modalScrollTargets.forEach(function (target) {
      target.html.classList.remove("loss-modal-open");
      target.body.classList.remove("loss-modal-open");
      target.html.style.overflow = target.htmlOverflow;
      target.body.style.overflow = target.bodyOverflow;
      target.body.style.touchAction = target.bodyTouch;
    });
    modalScrollTargets = null;
  }

  function syncRemoteControls() {
    var running = !!(remoteLossData && remoteLossData.running);
    var nextRunId = running ? String(remoteLossData.run_id || remoteLossData.log_path || "") : "";
    if (running && (!remoteWasRunning || (remoteRunId && nextRunId && nextRunId !== remoteRunId))) {
      activeLossSource = "remote";
    }
    if (!running && activeLossSource === "remote") {
      activeLossSource = "local";
    }
    remoteWasRunning = running;
    remoteRunId = running ? nextRunId : "";

    var label = running
      ? ("查看远程微调曲线 · " + (remoteLossData.run_name || "最新训练"))
      : "查看远程微调曲线";
    ["tabLossRemote", "modalTabRemote"].forEach(function (id) {
      var node = id === "modalTabRemote"
        ? (modalMask && modalMask.querySelector("#" + id))
        : A.el(id);
      if (!node) return;
      node.style.display = running ? "" : "none";
      node.textContent = label;
    });
    ["btnSyncRemoteLoss", "modalBtnSync"].forEach(function (id) {
      var node = id === "modalBtnSync"
        ? (modalMask && modalMask.querySelector("#" + id))
        : A.el(id);
      if (node) node.style.display = running ? "" : "none";
    });
  }

  function ensureWmDashboard(canvasEl) {
    if (!canvasEl || !canvasEl.parentNode || !canvasEl.parentNode.parentNode) return null;
    var wrap = canvasEl.parentNode;
    var parent = wrap.parentNode;
    var bar = wrap.previousElementSibling;
    if (!bar || !bar.dataset || bar.dataset.wmBar !== "1") {
      var doc = canvasEl.ownerDocument || document;
      bar = doc.createElement("div");
      bar.dataset.wmBar = "1";
      bar.style.cssText = "display:none;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:8px;margin-bottom:8px;padding:7px 10px;border:1px solid var(--border,#e4e7ec);border-radius:8px;background:var(--surface-2,#f8fafc);font-size:12px;";
      bar.innerHTML =
        '<div data-wm-kpis="1" style="display:flex;flex-wrap:wrap;align-items:center;gap:8px;"></div>' +
        '<div class="btn-group sm" data-wm-tabs="1">' +
          '<button class="btn sm primary" type="button" data-wm-mode="all">全部 5 曲线</button>' +
          '<button class="btn sm subtle" type="button" data-wm-mode="vla">动作 VLA</button>' +
          '<button class="btn sm subtle" type="button" data-wm-mode="wm">世界模型 WM</button>' +
        '</div>';
      bar.addEventListener("click", function (e) {
        var btn = e.target && e.target.closest ? e.target.closest("button[data-wm-mode]") : null;
        if (!btn) return;
        remoteCurveMode = btn.dataset.wmMode || "all";
        draw();
      });
      parent.insertBefore(bar, wrap);
    }
    return bar;
  }

  function renderWmDashboard(bar, cfg, show) {
    if (!bar) return;
    if (!show || !cfg || !cfg.hasWorldModel) {
      bar.style.display = "none";
      return;
    }
    bar.style.display = "flex";
    var kpiWrap = bar.querySelector("[data-wm-kpis]");
    if (kpiWrap) {
      kpiWrap.innerHTML = (cfg.kpiItems || []).map(function (item) {
        return '<span style="display:inline-flex;align-items:center;gap:4px;padding:2px 7px;border-radius:999px;background:var(--surface,#fff);border:1px solid var(--border,#e4e7ec);">' +
          '<span style="width:7px;height:7px;border-radius:50%;background:' + A.esc(item.color) + ';display:inline-block;"></span>' +
          '<span style="color:var(--text-2,#5b6b82);">' + A.esc(item.label) + '</span>' +
          '<strong style="color:' + A.esc(item.color) + ';font-variant-numeric:tabular-nums;">' + A.esc(item.value) + '</strong>' +
        '</span>';
      }).join("");
    }
    var btns = bar.querySelectorAll("button[data-wm-mode]");
    btns.forEach(function (btn) {
      var active = btn.dataset.wmMode === remoteCurveMode;
      btn.className = "btn sm " + (active ? "primary" : "subtle");
    });
  }

  function updateChartTarget(canvasEl, axesEl, boxEl, badgeEl, tabRemoteEl, tabLocalEl) {
    if (!canvasEl) return;
    var isRemote = (activeLossSource === "remote");
    var wmBar = ensureWmDashboard(canvasEl);
    if (tabRemoteEl) tabRemoteEl.className = "btn sm " + (isRemote ? "primary" : "subtle");
    if (tabLocalEl) tabLocalEl.className = "btn sm " + (!isRemote ? "primary" : "subtle");
    if (badgeEl) {
      badgeEl.style.display = isRemote ? "inline-block" : "none";
      if (remoteLossData) {
        badgeEl.textContent = (remoteLossData.running ? "远程运行中 · " : "远程 · ") +
          (remoteLossData.server || "172.16.221.13") +
          (remoteLossData.run_name ? " · " + remoteLossData.run_name : "") +
          (remoteLossData.has_world_model ? " · V5 世界模型" : "");
      }
    }

    if (isRemote) {
      var remoteValPoints = remoteLossData && Array.isArray(remoteLossData.val_points)
        ? remoteLossData.val_points : [];
      var pts = (remoteLossData && Array.isArray(remoteLossData.points)) ? remoteLossData.points : [];
      if (pts.length > 0 || remoteValPoints.length > 0) {
        var cfg = A.remoteLossConfig(remoteLossData, pts, remoteValPoints, remoteCurveMode);
        renderWmDashboard(wmBar, cfg, pts.length > 0);
        A.chart(canvasEl, pts, {
          xLabel: cfg.xLabel,
          yLabel: cfg.yLabel,
          series: cfg.series
        });
        if (axesEl) axesEl.textContent = cfg.axesText;
        if (boxEl) boxEl.textContent = cfg.summaryText;
      } else {
        renderWmDashboard(wmBar, null, false);
        A.chart(canvasEl, [], { xLabel: "训练步数", yLabel: "Train / Val Loss", yMin: 0,
          series: [{ name: "Train Loss", data: [] }, { name: "Val Loss", data: [] }] });
        if (boxEl) boxEl.textContent = remoteLossData && remoteLossData.summary
          ? remoteLossData.summary : "[远程微调] 正在连接服务器获取指标...";
      }
      return;
    }

    // 本地训练曲线
    renderWmDashboard(wmBar, null, false);
    var losses = series.trainPoints(), valLosses = series.valPoints(), axes = A.lossAxes(series.unit());
    axes.yLabel = "损失值（Train / Val Loss）";
    axes.series = [
      { name: "Train Loss", data: losses },
      { name: "Val Loss", data: valLosses }
    ];
    A.chart(canvasEl, losses, axes);
    if (axesEl) axesEl.textContent = 'X：' + axes.xLabel + ' · Y：' + axes.yLabel + ' · 显示最近 600 个训练位置';
    if (boxEl) {
      boxEl.textContent = "Train " + losses.length + " 点 · Val " + valLosses.length + " 点 (本地)";
    }
  }

  function draw() {
    syncRemoteControls();
    updateChartTarget(
      A.el("lossChart"),
      A.el("lossAxes"),
      A.el("lossCount"),
      A.el("lossRemoteBadge"),
      A.el("tabLossRemote"),
      A.el("tabLossLocal")
    );
    if (modalMask) {
      updateChartTarget(
        modalMask.querySelector("#modalLossCanvas"),
        modalMask.querySelector("#modalLossAxes"),
        modalMask.querySelector("#modalLossCount"),
        modalMask.querySelector("#modalLossBadge"),
        modalMask.querySelector("#modalTabRemote"),
        modalMask.querySelector("#modalTabLocal")
      );
    }
  }

  function openLossModal() {
    if (modalMask) return;
    var host = modalHost();
    modalMask = document.createElement("div");
    modalMask.className = "modal-mask loss-chart-modal";
    modalMask.style.cssText = "position:fixed;inset:0;width:100vw;height:100dvh;display:block;padding:16px;overflow:hidden;z-index:9000;background:rgba(16,24,40,.62);backdrop-filter:blur(4px);";

    modalMask.innerHTML =
      '<div class="client-modal" style="position:fixed;left:50%;top:50%;transform:translate(-50%,-50%);width:min(1160px,calc(100vw - 32px));height:min(86dvh,820px);max-height:calc(100dvh - 32px);display:flex;flex-direction:column;border-radius:12px;overflow:hidden;box-shadow:0 24px 64px rgba(0,0,0,.36);">' +
        '<div class="cm-head" style="padding:14px 20px;border-bottom:1px solid var(--border);display:flex;justify-content:space-between;align-items:center;">' +
          '<div style="display:inline-flex;align-items:center;gap:10px;">' +
            '<h2 style="margin:0;font-size:16px;font-weight:600;">Loss 指标 · 居中放大视图</h2>' +
            '<span class="badge ok" id="modalLossBadge" style="font-size:12px;font-weight:600;padding:2px 8px;">远程 · 172.16.221.13</span>' +
          '</div>' +
          '<div style="display:inline-flex;align-items:center;gap:8px;">' +
            '<div class="btn-group sm" id="modalLossTabs">' +
              '<button class="btn sm primary" type="button" id="modalTabRemote" title="切换查看远程微调曲线">查看远程微调曲线</button>' +
              '<button class="btn sm subtle" type="button" id="modalTabLocal" title="切换查看本地训练曲线">查看本地训练曲线</button>' +
            '</div>' +
            '<button class="btn sm" type="button" id="modalBtnSync" title="刷新远端指标">刷新指标</button>' +
            '<button class="btn subtle sm" type="button" id="modalCloseX" style="font-size:18px;line-height:1;padding:4px 8px;" title="关闭 (Esc)">✕</button>' +
          '</div>' +
        '</div>' +
        '<div class="cm-body" style="padding:16px 20px;flex:1;display:flex;flex-direction:column;min-height:0;background:var(--surface);">' +
          '<div style="flex:1;width:100%;height:58vh;min-height:420px;position:relative;" id="modalCanvasWrap">' +
            '<canvas id="modalLossCanvas" style="width:100%;height:100%;display:block;"></canvas>' +
          '</div>' +
          '<div style="margin-top:12px;display:flex;justify-content:space-between;align-items:center;flex-wrap:gap:8px;">' +
            '<p class="hint" id="modalLossAxes" style="margin:0;font-size:13px;"></p>' +
            '<span class="sub" id="modalLossCount" style="font-size:13px;font-weight:600;"></span>' +
          '</div>' +
        '</div>' +
        '<div class="cm-foot" style="padding:10px 20px;border-top:1px solid var(--border);display:flex;justify-content:space-between;align-items:center;background:var(--surface-2);">' +
          '<span class="hint" style="margin:0;font-size:12px;">提示：按 ESC 键或点击外部背景处可退出放大显示</span>' +
          '<button class="btn primary sm" type="button" id="modalCloseBtn">关闭</button>' +
        '</div>' +
      '</div>';

    host.doc.body.appendChild(modalMask);
    lockModalScroll(host.doc);
    function preventScroll(e) { e.preventDefault(); }
    modalMask._preventScroll = preventScroll;
    modalMask.addEventListener("wheel", preventScroll, { passive: false });
    modalMask.addEventListener("touchmove", preventScroll, { passive: false });

    function onKey(e) {
      if (e.key === "Escape") closeLossModal();
    }
    var eventDocs = host.doc === document ? [document] : [host.doc, document];
    eventDocs.forEach(function (doc) { doc.addEventListener("keydown", onKey); });
    modalMask._onKey = onKey;
    modalMask._eventDocs = eventDocs;

    modalMask.addEventListener("click", function(e) {
      if (e.target === modalMask) closeLossModal();
    });

    var closeX = modalMask.querySelector("#modalCloseX");
    var closeBtn = modalMask.querySelector("#modalCloseBtn");
    if (closeX) closeX.addEventListener("click", closeLossModal);
    if (closeBtn) closeBtn.addEventListener("click", closeLossModal);

    var tabR = modalMask.querySelector("#modalTabRemote");
    var tabL = modalMask.querySelector("#modalTabLocal");
    var btnS = modalMask.querySelector("#modalBtnSync");

    if (tabR) tabR.addEventListener("click", function() {
      if (!remoteLossData || !remoteLossData.running) return;
      activeLossSource = "remote";
      draw();
      syncRemoteMetrics();
    });
    if (tabL) tabL.addEventListener("click", function() {
      activeLossSource = "local";
      draw();
    });
    if (btnS) btnS.addEventListener("click", function() {
      if (!remoteLossData || !remoteLossData.running) return;
      syncRemoteMetrics();
    });

    setTimeout(function() {
      draw();
    }, 30);
  }

  function closeLossModal() {
    if (!modalMask) return;
    if (modalMask._onKey && modalMask._eventDocs) {
      modalMask._eventDocs.forEach(function (doc) {
        doc.removeEventListener("keydown", modalMask._onKey);
      });
    }
    if (modalMask._preventScroll) {
      modalMask.removeEventListener("wheel", modalMask._preventScroll);
      modalMask.removeEventListener("touchmove", modalMask._preventScroll);
    }
    modalMask.remove();
    modalMask = null;
    unlockModalScroll();
  }

  function renderStatus(s) {
    if (!s) return;
    var rt = A.runtime() || {}, rc = rt.client || {}, d = A.clientPrefs();
    A.el("kvStatus").innerHTML = [
      ["真机系统", s.platform], ["运行环境", s.active_env || "未选择"],
      ["访问设备", (d.alias || rc.alias || (rc.local ? "本机浏览器" : "未命名设备")) +
        " · " + (rc.ip || "IP 未知")],
      ["机械臂", s.connected ? (s.leader_port + " / " + s.follower_port) : "未连接"],
      ["串口状态", s.serial && s.serial.requires_chmod === false
        ? "无需授权（Windows COM 端口）"
        : (s.serial && s.serial.all_writable ? "已就绪" : "需授权")],
      ["当前任务", s.job ? s.job.name : "无"],
      ["耗时", s.job ? (s.job.elapsed + " s") : "-"],
      ["退出码", s.job && s.job.exit_code !== null ? s.job.exit_code : "-"]
    ].map(function (p) {
      return "<dt>" + A.esc(p[0]) + "</dt><dd>" + A.esc(p[1]) + "</dd>";
    }).join("");
  }

  var STATUS_LOADING = {
    title: "正在读取运行状态…",
    detail: "正在读取 /api/status 的真实状态", rows: 3
  };
  async function loadStatus() {
    A.showLoading("#kvStatus", STATUS_LOADING);
    try {
      renderStatus(await A.api.get("/api/status"));
    } catch (e) {
      A.loadError("#kvStatus", e, loadStatus);
    }
  }
  A.onStatus(renderStatus);   // 状态轮询成功时自动覆盖加载/失败状态框
  A.onTheme(function () { draw(); });
  A.onLog(function (ev) {
    if(series.add(ev))draw();
  });
  A.logs().forEach(function (ev) {
    series.add(ev);
  });
  draw();

  A.click("btnStop", function () {
    A.action(async function () {
      await A.stop();
      A.ok("已请求停止；归零任务会从当前位置受控收工", "#logsAlert");
      A.refreshStatus();
    }, "#logsAlert");
  });
  A.click("btnRefresh", function () {
    A.action(async function () {
      A.showLoading("#kvStatus", STATUS_LOADING);
      try {
        renderStatus(await A.api.get("/api/status"));
        A.ok("状态已刷新", "#logsAlert");
      } catch (e) {
        A.loadError("#kvStatus", e, function () { A.el("btnRefresh").click(); });
        throw e;
      }
    }, "#logsAlert");
  });
  A.click("btnClearLog", function () {
    A.el("logPanel").innerHTML = "";
    A.waitingLog(A.el("logPanel"), "显示已清空", "历史日志仍保留在后端，新日志会继续实时显示");
    A.ok("已清空显示（历史日志仍在后端）", "#logsAlert");
  });
  A.click("btnZoomLoss", openLossModal);
  A.click("lossChartWrap", openLossModal);
  A.click("tabLossRemote", function () {
    if (!remoteLossData || !remoteLossData.running) return;
    activeLossSource = "remote";
    draw();
    syncRemoteMetrics();
  });
  A.click("tabLossLocal", function () {
    activeLossSource = "local";
    draw();
  });
  A.click("btnSyncRemoteLoss", async function () {
    await syncRemoteMetrics();
    if (remoteLossData && remoteLossData.running) {
      A.ok("已同步远程服务器最新训练指标", "#logsAlert");
    }
  });

  window.addEventListener("resize", draw);
  loadStatus();
  syncRemoteMetrics();
  if (remoteTimer) clearInterval(remoteTimer);
  remoteTimer = setInterval(syncRemoteMetrics, 4000);
})();
