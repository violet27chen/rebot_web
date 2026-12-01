/* 策略评估独立面板 */
(async function () {
  "use strict";
  var A = window.APP;
  await A.init({ active: "eval", title: "快递分拣", subtitle: "定位 → 翻面 / 扫码 → 面单朝上与单号确认 → 分类出料" });
  A.attachLogPanel(A.el("logPanel"));

  function ckptLabel(p) {
    return String(p || "").replace(/^outputs\/train\//, "").replace(/\/pretrained_model$/, "");
  }

  async function loadCkptOptions(sel, preferred) {
    if (!sel) return;
    try {
      var r = await A.api.get("/api/checkpoints");
      var list = (r.checkpoints || []).filter(function (c) {
        return c.can_robot_eval === true || c.policy_type === 'act' || c.policy_type === 'smolvla';
      });
      if (!list.length) {
        sel.innerHTML = '<option value="">（暂无检查点，请先训练一次）</option>';
        return;
      }
      sel.innerHTML = list.map(function (c) {
        return '<option value="' + A.esc(c.path) + '" data-policy-type="' + A.esc(c.policy_type || '') + '">' + A.esc(ckptLabel(c.path)) + "</option>";
      }).join("");
      var want = String(preferred || "").trim();
      var hit = list.filter(function (c) { return c.path === want; })[0];
      sel.value = hit ? want : list[0].path;
      syncFlowControls();
    } catch (e) {
      sel.innerHTML = '<option value="">检查点读取失败</option>';
    }
  }

  function evalRepoDefault() {
    var d = new Date();
    var p = function (n) { return (n < 10 ? "0" : "") + n; };
    return "seeed/eval_" + d.getFullYear() + p(d.getMonth() + 1) + p(d.getDate()) +
      "_" + p(d.getHours()) + p(d.getMinutes()) + p(d.getSeconds());
  }

  /* ---------------- 快递单号自动识别与持久化保存（页面仅显示数量，单号写入文件供下载） ---------------- */
  var waybillBusy = false;
  var lastAnnouncedCount = -1;

  function populateWaybillCameras(cameras, preferred) {
    var sel = A.el("waybillCamSelect");
    if (!sel) return;
    var cur = preferred || sel.value || "all";
    var legacy = (cameras || []).find(function(c){return String(c.name) === cur;});
    if (legacy && !(cameras || []).some(function(c){return String(c.index_or_path)===cur;})) cur = String(legacy.index_or_path);
    var opts = ['<option value="all">全部已配置相机（自动轮询）</option>'];
    (cameras || []).forEach(function (c) {
      var name = String(c.name || c.index_or_path || "");
      var src = String(c.index_or_path !== undefined ? c.index_or_path : "");
      opts.push('<option value="' + A.esc(src) + '">' +
        A.esc(name + (src ? " (" + src + ")" : "")) + "</option>");
    });
    sel.innerHTML = opts.join("");
    if (Array.from(sel.options).some(function (o) { return o.value === cur; })) {
      sel.value = cur;
    } else {
      var stale = document.createElement('option');stale.value=cur;stale.textContent='已选相机已移除：'+cur;sel.appendChild(stale);sel.value=cur;
    }
  }

  function renderWaybillState(data, isManual) {
    if (!data) return;
    if(data.processing){A.el('waybillScanState').textContent=data.message||'扫码识别正在进行，采集继续运行';return;}
    if(data.error)A.el('waybillScanState').textContent='扫码暂不可用：'+data.error;
    var banner = A.el("waybillBanner");
    var labelEl = A.el("waybillBannerLabel");
    var codeEl = A.el("waybillBannerCode");
    var metaEl = A.el("waybillBannerMeta");
    var countEl = A.el("waybillCountNum");
    var stateEl = A.el("waybillScanState");

    var totalCount = Number(data.count || 0);
    var latest = data.latest;
    var foundNow = Boolean(data.found);

    if (countEl) {
      countEl.textContent = totalCount + " 个";
    }

    if (foundNow || (latest && totalCount > 0)) {
      if (banner) {
        banner.style.borderColor = "#16a34a";
        banner.style.background = "rgba(22,163,74,0.10)";
      }
      if (labelEl) {
        labelEl.textContent = foundNow ? "画面当前已识别到快递单号" : "最近已识别并保存快递单号";
        labelEl.style.color = "#15803d";
        labelEl.style.fontWeight = "600";
      }
      if (codeEl) {
        codeEl.textContent = "已识别到快递单号（累计已扫 " + totalCount + " 个）";
        codeEl.style.color = "#14532d";
      }
      if (metaEl && latest) {
        metaEl.innerHTML =
          '<span class="badge ok">' + A.esc(latest.type || "Barcode") + "</span> · " +
          "<span>识别相机：" + A.esc(latest.camera || "-") + "</span> · " +
          "<span>最近识别时间：" + A.esc(latest.time || "-") + "</span> · " +
          "<span>具体单号已自动保存，可点击下方按钮下载文件查看</span>";
      }
    } else {
      if (banner) {
        banner.style.borderColor = "var(--border,#cbd5e1)";
        banner.style.background = "var(--bg-subtle,rgba(148,163,184,0.08))";
      }
      if (labelEl) {
        labelEl.textContent = "当前识别状态";
        labelEl.style.color = "var(--muted,#64748b)";
        labelEl.style.fontWeight = "400";
      }
      if (codeEl) {
        codeEl.textContent = "正在自动扫描快递单号…（已扫 0 个）";
        codeEl.style.color = "";
      }
      if (metaEl) {
        metaEl.textContent = "将快递面单朝向任意已配置摄像头即可自动识别并保存到单号文件";
      }
    }

    if (stateEl && data.scanned_cameras && data.scanned_cameras.length) {
      var camSummary = data.scanned_cameras.map(function (sc) {
        return sc.name + (sc.ok ? ("(清晰度 " + sc.sharpness + ")") : "(未就绪)");
      }).join(" / ");
      stateEl.textContent = "自动扫码中：" + camSummary + " · 已自动保存 " + totalCount + " 个单号";
    }

    var previewGrid = A.el("waybillPreviewGrid");
    if (previewGrid && data.scanned_cameras && data.scanned_cameras.length) {
      A.renderWaybillPreview(previewGrid, data.scanned_cameras, {
        foundHint: "已识别快递单号并写入文件"
      });
    }

    var newCodes = data.new_codes || [];
    if (newCodes.length && totalCount !== lastAnnouncedCount) {
      lastAnnouncedCount = totalCount;
      A.toast("已识别并保存新的快递单号（累计已扫 " + totalCount + " 个）", "ok");
    } else if (isManual) {
      if (foundNow) {
        A.toast("已识别到快递单号（累计已扫 " + totalCount + " 个）", "ok");
      } else if (data.error) {
        A.toast("扫码未成功：" + data.error, "warn");
      } else {
        A.toast("当前画面未检测到面单条码/二维码", "info");
      }
    }
  }

  async function scanWaybillOnce(isManual) {
    if (waybillBusy) return;
    waybillBusy = true;
    var btn = A.el("btnScanWaybill");
    if (isManual && btn) {
      btn.disabled = true;
      btn.textContent = "正在扫描…";
    }
    try {
      var camSel = A.el("waybillCamSelect");
      var cam = (camSel && camSel.value) || "all";
      var r = await A.api.post("/api/waybill/scan", { camera: cam, save: true, include_preview: false });
      renderWaybillState(r, isManual);
    } catch (e) {
      A.el('waybillScanState').textContent='扫码失败：'+e.message;
      if (isManual) A.toast("扫描失败：" + e.message, "err");
    } finally {
      waybillBusy = false;
      if (isManual && btn) {
        btn.disabled = false;
        btn.textContent = "立即扫一次";
      }
    }
  }

  function downloadWaybillFile(fmt) {
    var a = document.createElement("a");
    a.href = "/api/waybill/download?format=" + encodeURIComponent(fmt || "csv");
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    A.ok("正在下载已扫快递单号文件（." + (fmt || "csv") + "）", "#evalAlert");
  }

  async function loadWaybillHistory() {
    try {
      var r = await A.api.get("/api/waybill/history");
      lastAnnouncedCount = Number(r.count || 0);
      renderWaybillState(r, false);
    } catch (e) { /* ignore */ }
  }

  if (A.el("btnDownloadWaybillCsv")) {
    A.click("btnDownloadWaybillCsv", function () { downloadWaybillFile("csv"); });
  }
  if (A.el("btnDownloadWaybillTxt")) {
    A.click("btnDownloadWaybillTxt", function () { downloadWaybillFile("txt"); });
  }
  if (A.el("btnScanWaybill")) {
    A.click("btnScanWaybill", function () { scanWaybillOnce(true); });
  }
  if (A.el("btnClearWaybill")) {
    A.click("btnClearWaybill", function () {
      A.action(async function () {
        var r = await A.api.post("/api/waybill/clear", {});
        lastAnnouncedCount = 0;
        renderWaybillState(r, false);
        A.ok("已清空保存的快递单号记录", "#evalAlert");
      }, "#evalAlert");
    });
  }

  var waybillTimer = setInterval(function () {
    if (document.hidden) return;
    var autoEval = A.el("chkAutoScanWaybill") ? A.el("chkAutoScanWaybill").checked : true;
    var autoIdle = A.el("chkIdleScanWaybill") ? A.el("chkIdleScanWaybill").checked : true;
    var st = A.status();
    var isEvalRunning = Boolean(st && st.running && st.job && (st.job.kind === "eval" || st.job.kind === "record"));
    if (isEvalRunning ? autoEval : autoIdle) {
      scanWaybillOnce(false);
    }
  }, 1200);
  window.addEventListener("pagehide", function () {
    clearInterval(waybillTimer);
    A.stopWaybillPreview(A.el("waybillPreviewGrid"));
  });

  function syncEvalModeUI() {
    var chk = A.el("chkContinuousSort");
    var contRow = A.el("continuousSortRow");
    var fixedRow = A.el("fixedEpisodeRow");
    var btn = A.el("btnEval");
    var isCont = chk ? chk.checked : false;
    if (contRow) contRow.style.opacity = isCont ? "1" : "0.5";
    if (fixedRow) fixedRow.style.opacity = isCont ? "0.55" : "1";
    if (btn) btn.textContent = isCont ? "开始持续分拣" : "开始评估";
    syncFlowControls();
    renderInferenceMode(A.status());
  }

  function syncFlowControls() {
    var select = A.q('#evalForm [name="policy_path"]');
    var option = select && select.selectedOptions[0];
    var type = option && option.dataset.policyType;
    var field = A.q('#evalForm [name="flow_matching_steps"]');
    var maxStep = A.q('#evalForm [name="async_max_step_deg"]');
    var maxStepHint = A.el('evalMaxStepHint');
    var hint = A.el('flowSamplerHint');
    var asyncLabel = A.el('asyncInferenceLabel');
    var asyncHint = A.el('asyncInferenceHint');
    var stepLimit = (type === 'wallx' || type === 'lingbotvla') ? '8' : '5';
    if (maxStep) maxStep.max = stepLimit;
    if (maxStepHint) maxStepHint.textContent = '可填 0.1–' + stepLimit + '°。';
    if (!field) return;
    field.disabled = false;
    field.readOnly = type === 'act';
    if (type === 'act') field.value = '0';
    if (hint) hint.textContent = type === 'act' ? 'ACT没有Flow Matching采样器，此项不适用。' :
      type === 'wallx' ? 'Wall-OSS-0.5 使用固定的 Flow 动作专家，本项由模型配置决定。' :
      'SmolVLA使用Flow Matching生成动作块；0沿用检查点，次数越高通常越慢。';
    if (type === 'wallx') {
      if (asyncLabel) asyncLabel.textContent = '异步预取推理';
    } else {
      if (asyncLabel) asyncLabel.textContent = '异步推理';
    }
  }
  A.q('#evalForm [name="policy_path"]').addEventListener('change', syncFlowControls);

  function renderInferenceMode(status) {
    var node = A.el('evalInferenceMode');
    if (!node) return;
    var job = status && status.job;
    if (status && status.running && job && job.kind === 'eval') {
      var isWallX = job.policy_type === 'wallx';
      var label = isWallX ? 'Wall-OSS-0.5' : (job.policy_type === 'smolvla' ? 'SmolVLA' : (job.policy_type === 'act' ? 'ACT' : '策略'));
      var details = job.inference_details;
      if (isWallX) {
        node.textContent = job.inference_mode === 'async_policy' ?
          '本次任务：' + label + ' · 异步预取推理' :
          (job.inference_mode === 'synchronous' ? '本次任务：' + label + ' · 同步分块推理' :
            '本次任务的推理模式请查看启动日志');
        return;
      }
      if (job.inference_mode === 'async_policy' && details) {
        node.textContent = '本次任务：' + label + ' · n_action_steps=' + details.action_chunk_steps +
          ' / chunk_size=' + details.model_chunk_size +
          (details.policy_type === 'smolvla' ? ' · Flow Matching ' + details.flow_matching_steps + '次' : '') +
          ' · Async独立进程';
        return;
      }
      node.textContent = job.inference_mode === 'async_policy' ? '本次任务：' + label + ' 独立进程异步推理' :
        (job.inference_mode === 'synchronous' ? '本次任务：同步推理；修改异步选项将在下次启动生效' : '本次任务的推理模式请查看启动日志');
      return;
    }
    var input = A.q('#evalForm [name="async_inference"]');
    var select = A.q('#evalForm [name="policy_path"]');
    var option = select && select.selectedOptions[0];
    var type = option && option.dataset.policyType;
    var label = type === 'lingbotvla' ? 'LingBot-VLA' : (type === 'wallx' ? 'Wall-OSS-0.5' : (type === 'smolvla' ? 'SmolVLA' : (type === 'act' ? 'ACT' : '策略')));
    node.textContent = input && input.checked ?
      '下次启动：' + label + (type === 'lingbotvla' ? ' 异步重叠推理' : (type === 'wallx' ? ' 异步预取推理' : ' 独立进程异步推理')) :
      '下次启动：' + label + (type === 'lingbotvla' ? ' 同步分块推理（推理时保持当前位置）' : (type === 'wallx' ? ' 同步分块推理（推理时保持当前位置）' : ' 同步推理'));
  }
  A.onStatus(renderInferenceMode);
  A.q('#evalForm [name="async_inference"]').addEventListener('change', function () { renderInferenceMode(A.status()); });

  if (A.el("chkContinuousSort")) {
    A.el("chkContinuousSort").addEventListener("change", syncEvalModeUI);
  }

  function evalFormConfig(settings) {
    var values = Object.assign({ continuous_sort: true, idle_stop_s: 8, max_sort_time_s: 600, flow_matching_steps: 0 }, settings || {});
    if (values.n_action_steps === undefined) values.n_action_steps = values.async_chunk_size || 0;
    return values;
  }

  async function loadConfig() {
    try {
      var c = await A.api.get("/api/config");
      populateWaybillCameras(c.cameras || [], ((c.ui_preferences || {}).eval || {}).waybillCamSelect);
      var evCfg = evalFormConfig(c.eval);
      A.fillForm(A.el("evalForm"), evCfg);
      syncEvalModeUI();
      var repo = A.q('#evalForm [name="repo_id"]');
      if (repo && !repo.value.trim()) repo.value = evalRepoDefault();
      await loadCkptOptions(A.q('#evalForm [name="policy_path"]'),
        c.eval && c.eval.policy_path);
      syncFlowControls();
      renderInferenceMode(A.status());
      A.clearState(A.el("evalForm"));
    } catch (e) {
      A.loadError(A.el("evalForm"), e, loadConfig, { attach: true });
      A.setAlert("#evalAlert", e.message, "err");
    }
  }

  A.el("evalForm").addEventListener("submit", function (e) {
    e.preventDefault();
    A.action(async function () {
      await A.autosave.flush();
      A.ok("评估参数已保存", "#evalAlert");
    }, "#evalAlert");
  });
  A.click("btnReloadCkpt", function () {
    A.action(async function () {
      var sel = A.q('#evalForm [name="policy_path"]');
      await loadCkptOptions(sel, sel && sel.value);
      A.ok("检查点列表已刷新", "#evalAlert");
    }, "#evalAlert");
  });
  A.click("btnNewEvalName", function () {
    var el = A.q('#evalForm [name="repo_id"]');
    if (el) el.value = evalRepoDefault();
    if (el) el.dispatchEvent(new Event("change", {bubbles:true}));
    A.ok("已生成新的评估数据集名：" + (el ? el.value : ""), "#evalAlert");
  });
  A.click("btnEval", function () {
    A.action(async function () {
      A.clearAlert("#evalAlert");
      var form = A.el("evalForm");
      if (!A.q('[name="policy_path"]', form).value) {
        throw new Error("请先选择策略检查点：还没有可用检查点，请先训练一次");
      }
      syncFlowControls();
      var maxStep = A.el("evalMaxStepDeg");
      if (maxStep && !maxStep.checkValidity()) {
        maxStep.closest("details").open = true;
        maxStep.reportValidity();
        return;
      }
      var repoInput = A.q('[name="repo_id"]', form);
      var exists = false;
      try {
        var r = await A.api.get("/api/datasets");
        exists = (r.datasets || []).some(function (d) {
          return d.repo_id === repoInput.value.trim();
        });
      } catch (e) { /* ignore */ }
      if (!repoInput.value.trim() || exists) {
        repoInput.value = evalRepoDefault();
        A.toast("评估数据集自动命名为 " + repoInput.value, "info");
      }
      var selected = A.formData(form);
      await A.autosave.flush();
      await A.saveConfig({ eval: selected });
      var started = await A.api.post("/api/eval", { eval: selected });
      var policyLabel = started.policy_type === 'smolvla' ? 'SmolVLA' : (started.policy_type === 'wallx' ? 'Wall-OSS-0.5' : (started.policy_type === 'act' ? 'ACT' : '策略'));
      A.ok(started.inference_mode === 'async_policy' ? policyLabel + ' 异步评估任务已启动' :
        (started.inference_mode === 'synchronous' ? '同步评估任务已启动' : '评估任务已启动，执行模式见启动日志'), "#evalAlert");
      A.refreshStatus();
    }, "#evalAlert");
  });
  A.click("btnEvalStop", function () {
    A.action(async function () {
      await A.stop();
      A.ok("已请求停止；归零任务会从当前位置受控收工", "#evalAlert");
    }, "#evalAlert");
  });
  A.click('btnEvalHomeDisable',function(){A.action(async function(){
    var host=window.parent!==window?window.parent:window;
    if(!host.JOB_CONSOLE||!host.JOB_CONSOLE.finishEvaluation)throw new Error('请刷新控制台加载一键收工功能');
    var result=await host.JOB_CONSOLE.finishEvaluation();
    if(result)A.ok('已启动收工归零并失能，进度见全局任务日志','#evalAlert');
  },'#evalAlert');});

//  /* ---------------- 语音助手「小机」· 端到端语音对话 & 热备演示 ---------------- */
//  var lastVoiceState = "";
//  var lastVoiceEventTs = 0;
//  var voicePollTimer = null;
//  var lastVoiceData = {};
//  var omniFormHydrated = false;
//  var lastChatSignature = "";

//  function speakZh(text) {
//    if ((lastVoiceData && lastVoiceData.mode === "omni")) return;
//    var ttsChk = A.el("chkVoiceTts");
//    if ((ttsChk && !ttsChk.checked) || !window.speechSynthesis || !text) return;
//    try {
//      window.speechSynthesis.cancel();
//      var u = new SpeechSynthesisUtterance(text);
//      u.lang = "zh-CN";
//      u.rate = 1.08;
//      window.speechSynthesis.speak(u);
//    } catch (e) { /* ignore browser TTS errors */ }
//  }

//  function populateVoiceMics(sources, activeSource) {
//    var sel = A.el("voiceMicSelect");
//    if (!sel) return;
//    var cur = sel.value || activeSource || "";
//    var opts = ['<option value="">系统默认麦克风</option>'];
//    (sources || []).forEach(function (s) {
//      opts.push('<option value="' + A.esc(s.id) + '">' + A.esc(s.label || s.id) + "</option>");
//    });
//    sel.innerHTML = opts.join("");
//    if (cur && Array.from(sel.options).some(function (o) { return o.value === cur; })) {
//      sel.value = cur;
//    }
//  }

//  function hydrateOmniFields(omni) {
//    if (!omni) return;
//    var keyEl = A.el("omniApiKeyInput");
//    if (keyEl) {
//      keyEl.placeholder = omni.has_api_key
//        ? ("已配置 (" + (omni.api_key_masked || "sk-***") + ")，留空保持不变")
//        : "未配置；输入新 Key 保存";
//    }
//    if (omniFormHydrated) return;
//    omniFormHydrated = true;
//    var active = document.activeElement;
//    var setVal = function (id, val) {
//      var el = A.el(id);
//      if (el && el !== active && val !== undefined && val !== null) el.value = String(val);
//    };
//    var setChk = function (id, val) {
//      var el = A.el(id);
//      if (el && el !== active && val !== undefined) el.checked = Boolean(val);
//    };
//    setVal("omniNameInput", omni.assistant_name || "小机");
//    setVal("omniVoiceSelect", omni.voice || "Tina");
//    setVal("omniModelInput", omni.model || "qwen3.8-omni-flash-realtime");
//    setVal("omniWsUrlInput", omni.ws_url || "wss://dashscope.aliyuncs.com/api-ws/v1/realtime");
//    setChk("chkOmniSpeaker", omni.speaker_enabled !== false);
//    setChk("chkOmniEchoGuard", omni.echo_guard !== false);
//  }

//  function renderVoiceChatFeed(omni, assistantName) {
//    var feed = A.el("voiceChatFeed");
//    if (!feed) return;
//    var msgs = (omni && omni.messages) ? omni.messages.slice() : [];
//    var partial = (omni && omni.partial_text) ? String(omni.partial_text) : "";
//    var sig = JSON.stringify(msgs) + "|" + partial;
//    if (sig === lastChatSignature) return;
//    lastChatSignature = sig;
//    if (!msgs.length && !partial) {
//      feed.innerHTML = '<div class="muted">暂无对话记录，开启麦克风或下方发送文字即可与「' + A.esc(assistantName) + '」对话…</div>';
//      return;
//    }
//    var nearBottom = (feed.scrollHeight - feed.scrollTop - feed.clientHeight) < 40;
//    var html = msgs.map(function (m) {
//      var role = m.role || "assistant";
//      var label = role === "user" ? "我" : (role === "tool" ? "机械臂动作" : (m.name || assistantName));
//      var color = role === "user" ? "#1d4ed8" : (role === "tool" ? "#047857" : "#7c3aed");
//      return '<div style="margin-bottom:4px"><strong style="color:' + color + '">' + A.esc(label) + '：</strong><span>' + A.esc(m.text || "") + "</span></div>";
//    });
//    if (partial) {
//      html.push('<div style="margin-bottom:4px;opacity:0.85"><strong style="color:#7c3aed">' + A.esc(assistantName) + '：</strong><span>' + A.esc(partial) + "…</span></div>");
//    }
//    feed.innerHTML = html.join("");
//    if (nearBottom || partial) feed.scrollTop = feed.scrollHeight;
//  }

//  var STANDBY_LABELS = {
//    idle: ["未启动热备", ""],
//    starting: ["正在启动热备进程…", "warn"],
//    loading: ["正在加载 7B 模型…", "warn"],
//    warming: ["正在预热 RTX 5090 CUDA…", "warn"],
//    moving_hover: ["正在移动到待命悬停位…", "warn"],
//    standby: ["热备就绪 · 等待指令", "ok"],
//    running: ["正在闭环推快递…", "ok"],
//    returning_hover: ["正在返回悬停待命位…", "warn"],
//    exiting: ["正在安全归零收工…", "warn"]
//  };

//  function renderVoiceStatus(raw) {
//    if (!raw) return false;
//    var data = lastVoiceData = Object.assign({}, lastVoiceData, raw);
//    var mode = data.mode || data.configured_mode || "omni";
//    var omni = data.omni || {};
//    var assistantName = data.assistant_name || omni.assistant_name || "小机";
//    populateVoiceMics(data.sources || [], data.source || "");
//    hydrateOmniFields(omni);

//    var modeSel = A.el("voiceModeSelect");
//    if (modeSel && document.activeElement !== modeSel && modeSel.value !== mode) {
//      modeSel.value = mode;
//    }

//    var standby = data.standby || { running: false, state: "idle", round_count: 0 };
//    var sbState = standby.state || "idle";
//    var sbBadge = A.el("voiceStandbyBadge");
//    var micBadge = A.el("voiceMicBadge");
//    var connBadge = A.el("voiceConnBadge");
//    var roundText = A.el("voiceRoundText");
//    var txEl = A.el("voiceTranscriptText");
//    var detailEl = A.el("voiceStatusDetail");
//    var bar = A.el("voiceLevelBar");
//    var banner = A.el("voiceBanner");
//    var metaEl = A.el("voiceModelMeta");

//    if (metaEl) {
//      if (mode === "omni") {
//        metaEl.textContent = "端到端语音大模型「" + assistantName + "」(" + (omni.model || "qwen3.8-omni-flash-realtime") +
//          " · 音色 " + (omni.voice || "Tina") + " · 不占本地显存)";
//      } else {
//        metaEl.textContent = data.model_ready
//          ? (data.recognizer_loaded ? "离线中文模型已就绪（CPU 实时解码）" : "离线中文模型已安装（点击即加载）")
//          : "未检测到离线中文语音模型";
//      }
//    }

//    var pair = STANDBY_LABELS[sbState] || [sbState, ""];
//    if (sbBadge) {
//      sbBadge.textContent = pair[0];
//      sbBadge.className = "badge" + (pair[1] ? " " + pair[1] : "");
//    }
//    if (micBadge) {
//      micBadge.textContent = data.listening ? "正在监听" : "麦克风未开启";
//      micBadge.className = "badge" + (data.listening ? " ok" : "");
//    }
//    if (connBadge) {
//      if (mode === "omni") {
//        if (omni.speaking) {
//          connBadge.textContent = assistantName + "回复中";
//          connBadge.className = "badge ok";
//        } else if (omni.connected) {
//          connBadge.textContent = assistantName + "在线";
//          connBadge.className = "badge ok";
//        } else if (omni.connection_state === "connecting" || omni.connection_state === "reconnecting") {
//          connBadge.textContent = assistantName + "连接中…";
//          connBadge.className = "badge warn";
//        } else if (omni.connection_state === "error") {
//          connBadge.textContent = assistantName + "连接失败";
//          connBadge.className = "badge err";
//        } else {
//          connBadge.textContent = assistantName + "未连接";
//          connBadge.className = "badge";
//        }
//      } else {
//        connBadge.textContent = "离线本地模式";
//        connBadge.className = "badge" + (data.listening ? " ok" : "");
//      }
//    }
//    if (roundText) {
//      roundText.textContent = "已完成 " + Number(standby.round_count || 0) + " 轮";
//    }
//    if (bar) {
//      bar.style.width = (data.listening ? Math.min(100, Number(data.audio_level || 0)) : 0) + "%";
//    }
//    if (banner) {
//      banner.style.borderColor = sbState === "standby" ? "#16a34a" : (sbState === "running" ? "#2563eb" : (omni.connected ? "#7c3aed" : "var(--border,#cbd5e1)"));
//      banner.style.background = sbState === "standby" ? "rgba(22,163,74,0.09)" : (omni.connected ? "rgba(124,58,237,0.06)" : "var(--bg-subtle,rgba(148,163,184,0.08))");
//    }

//    if (txEl) {
//      if (data.partial_text) {
//        txEl.textContent = (mode === "omni" ? (assistantName + "：「") : "正在识别：「") + data.partial_text + "」";
//      } else if (mode === "omni" && omni.last_assistant_text) {
//        txEl.textContent = assistantName + "：「" + omni.last_assistant_text + "」";
//      } else if (data.last_final_text) {
//        txEl.textContent = "最近识别：「" + data.last_final_text + "」";
//      } else if (sbState === "standby") {
//        txEl.textContent = "热备已就绪！现在可直接说「开始推快递」（模型常驻显存，零等待立即启动）";
//      } else if (sbState === "running") {
//        txEl.textContent = "正在执行第 " + Number(standby.round_count || 1) + " 轮闭环推箱…（可说「停止」中止回悬停）";
//      } else if (mode === "omni" && omni.connected) {
//        txEl.textContent = "「" + assistantName + "」已上线！可以直接说「开始热身 / 准备干活」，或自由对话查询单号";
//      } else {
//        txEl.textContent = "点击「开启麦克风对话」后，直接说「开始热身 / 准备干活」即可热身；就绪后随时推快递…";
//      }
//    }
//    if (detailEl) {
//      if (data.last_error) {
//        detailEl.textContent = "语音异常：" + data.last_error;
//      } else {
//        detailEl.textContent = mode === "omni"
//          ? "支持语音聊天问答 + 工具调用驱动机械臂：开始热身、推快递、中止回悬停、查询已扫单号、收工归零"
//          : "离线指令：「开始热身 / 准备干活」「开始推快递」「停止 / 停下来」「收工 / 归零」";
//      }
//    }

//    renderVoiceChatFeed(omni, assistantName);

//    if (lastVoiceState && sbState !== lastVoiceState) {
//      if (sbState === "standby") speakZh(lastVoiceState === "returning_hover" ? "已回到待命位，可以继续推快递" : "热备已就绪，请说开始推快递");
//      else if (sbState === "running") speakZh("收到，开始推快递");
//      else if (sbState === "exiting") speakZh("正在安全归零收工");
//    }
//    lastVoiceState = sbState;

//    var latestEv = (data.recent_events || [])[0];
//    if (latestEv && latestEv.ts && latestEv.ts > lastVoiceEventTs) {
//      lastVoiceEventTs = latestEv.ts;
//      A.toast("语音触发「" + latestEv.text + "」→ " + latestEv.action, "ok");
//    }

//    var btnStart = A.el("btnVoiceStandbyStart");
//    var btnListen = A.el("btnVoiceListenToggle");
//    var btnPush = A.el("btnVoicePushNow");
//    var btnAbort = A.el("btnVoiceAbortRound");
//    var btnStop = A.el("btnVoiceStandbyStop");
//    var btnSendText = A.el("btnVoiceSendText");
//    if (btnStart) btnStart.disabled = Boolean(standby.running);
//    if (btnListen) btnListen.textContent = data.listening ? "关闭麦克风对话" : "开启麦克风对话";
//    if (btnPush) btnPush.disabled = sbState !== "standby";
//    if (btnAbort) btnAbort.disabled = sbState !== "running";
//    if (btnStop) btnStop.disabled = !standby.running;
//    if (btnSendText) btnSendText.disabled = !omni.connected;

//    return Boolean(data.listening || standby.running || omni.connected || omni.connection_state === "connecting" || omni.connection_state === "reconnecting");
//  }

//  async function pollVoiceStatus() {
//    var active = false;
//    try {
//      var data = await A.api.get("/api/voice/status");
//      active = renderVoiceStatus(data);
//    } catch (e) { /* ignore transient poll errors */ }
//    if (voicePollTimer) clearTimeout(voicePollTimer);
//    voicePollTimer = setTimeout(pollVoiceStatus, active ? 400 : 2000);
//  }

//  async function saveOmniConfigFromUI(showToast) {
//    var nameEl = A.el("omniNameInput");
//    var voiceEl = A.el("omniVoiceSelect");
//    var modelEl = A.el("omniModelInput");
//    var urlEl = A.el("omniWsUrlInput");
//    var keyEl = A.el("omniApiKeyInput");
//    var spkEl = A.el("chkOmniSpeaker");
//    var echoEl = A.el("chkOmniEchoGuard");
//    var modeEl = A.el("voiceModeSelect");
//    var payload = {
//      mode: modeEl ? modeEl.value : "omni",
//      assistant_name: nameEl ? nameEl.value.trim() : "小机",
//      voice: voiceEl ? voiceEl.value : "Tina",
//      model: modelEl ? modelEl.value.trim() : "qwen3.8-omni-flash-realtime",
//      ws_url: urlEl ? urlEl.value.trim() : "wss://dashscope.aliyuncs.com/api-ws/v1/realtime",
//      speaker_enabled: spkEl ? spkEl.checked : true,
//      echo_guard: echoEl ? echoEl.checked : true
//    };
//    if (keyEl && keyEl.value.trim()) {
//      payload.api_key = keyEl.value.trim();
//    }
//    var res = await A.api.post("/api/voice/omni/config", payload);
//    if (keyEl) keyEl.value = "";
//    omniFormHydrated = false;
//    if (res && res.voice) renderVoiceStatus(res.voice);
//    if (showToast) A.ok("「" + payload.assistant_name + "」语音模型配置已保存（若已连接请重新开关一次麦克风生效）", "#evalAlert");
//  }

//  if (A.el("voiceModeSelect")) {
//    A.el("voiceModeSelect").addEventListener("change", function () {
//      A.action(async function () {
//        var mode = A.el("voiceModeSelect").value;
//        var res = await A.api.post("/api/voice/omni/config", { mode: mode });
//        if (res && res.voice) renderVoiceStatus(res.voice);
//        A.toast("语音模式已切换为：" + (mode === "omni" ? "端到端语音大模型「小机」" : "纯本地离线指令"), "info");
//      }, "#evalAlert");
//    });
//  }
//  if (A.el("btnOmniSaveConfig")) {
//    A.click("btnOmniSaveConfig", function () {
//      A.action(function () { return saveOmniConfigFromUI(true); }, "#evalAlert");
//    });
//  }

//  async function sendOmniText() {
//    var inp = A.el("voiceTextInput");
//    if (!inp) return;
//    var text = inp.value.trim();
//    if (!text) return;
//    var res = await A.api.post("/api/voice/omni/text", { text: text });
//    inp.value = "";
//    if (res && res.voice) renderVoiceStatus(res.voice);
//    pollVoiceStatus();
//  }
//  if (A.el("btnVoiceSendText")) {
//    A.click("btnVoiceSendText", function () {
//      A.action(sendOmniText, "#evalAlert");
//    });
//  }
//  if (A.el("voiceTextInput")) {
//    A.el("voiceTextInput").addEventListener("keydown", function (ev) {
//      if (ev.key === "Enter") {
//        ev.preventDefault();
//        A.action(sendOmniText, "#evalAlert");
//      }
//    });
//  }

//  A.click("btnVoiceStandbyStart", function () {
//    A.action(async function () {
//      A.clearAlert("#evalAlert");
//      var form = A.el("evalForm");
//      if (!A.q('[name="policy_path"]', form).value) {
//        throw new Error("请先选择策略检查点");
//      }
//      var selected = A.formData(form);
//      await A.autosave.flush();
//      await A.saveConfig({ eval: selected });
//      var micSel = A.el("voiceMicSelect");
//      var res = await A.api.post("/api/voice/standby/start", {
//        eval: selected,
//        source: micSel ? micSel.value : ""
//      });
//      renderVoiceStatus(Object.assign({}, res.voice || {}, { standby: res.standby }));
//      A.ok("语音热备待命已启动（模型加载与预热约需 15–20s）", "#evalAlert");
//      A.refreshStatus();
//      pollVoiceStatus();
//    }, "#evalAlert");
//  });
//  A.click("btnVoiceListenToggle", function () {
//    A.action(async function () {
//      var cur = Boolean(lastVoiceData && lastVoiceData.listening);
//      var micSel = A.el("voiceMicSelect");
//      var modeSel = A.el("voiceModeSelect");
//      var mode = modeSel ? modeSel.value : "omni";
//      var res = await A.api.post("/api/voice/listen", {
//        enabled: !cur,
//        source: micSel ? micSel.value : "",
//        mode: mode
//      });
//      renderVoiceStatus(res);
//      A.ok(!cur ? ("已开启" + (mode === "omni" ? "「小机」端到端实时语音对话" : "离线中文语音监听")) : "已关闭语音对话监听", "#evalAlert");
//      pollVoiceStatus();
//    }, "#evalAlert");
//  });
//  A.click("btnVoicePushNow", function () {
//    A.action(async function () {
//      var res = await A.api.post("/api/voice/trigger", { action: "push", text: "网页按钮触发", source: "ui" });
//      renderVoiceStatus({ standby: res.standby });
//      A.ok("已触发立即推一次！", "#evalAlert");
//      pollVoiceStatus();
//    }, "#evalAlert");
//  });
//  A.click("btnVoiceAbortRound", function () {
//    A.action(async function () {
//      var res = await A.api.post("/api/voice/trigger", { action: "abort_round", text: "网页中止本轮", source: "ui" });
//      renderVoiceStatus({ standby: res.standby });
//      A.ok("已请求中止本轮并返回悬停待命位", "#evalAlert");
//      pollVoiceStatus();
//    }, "#evalAlert");
//  });
//  A.click("btnVoiceStandbyStop", function () {
//    A.action(async function () {
//      var res = await A.api.post("/api/voice/standby/stop", {});
//      renderVoiceStatus({ standby: res.standby });
//      A.ok("已发送收工归零命令，退出语音热备演示", "#evalAlert");
//      A.refreshStatus();
//      pollVoiceStatus();
//    }, "#evalAlert");
//  });

  /* ---------------- 物理裁判自动打分（页内运行 + 红绿牌评分图与明细展示） ---------------- */
  var rewardBusy = false;

  function formatSigned(val, decimals) {
    var num = Number(val);
    if (!Number.isFinite(num)) return "--";
    var fixed = num.toFixed(decimals === undefined ? 1 : decimals);
    return num > 0 ? ("+" + fixed) : fixed;
  }

  function populateRewardRunSelect(availableRuns, scoredRuns, selectedRunId) {
    var sel = A.el("rewardRunSelect");
    if (!sel) return;
    var cur = selectedRunId !== undefined ? String(selectedRunId || "") : String(sel.value || "");
    var seen = {};
    var opts = ['<option value="">最新一局（自动）</option>'];
    (availableRuns || []).forEach(function (r) {
      var rid = String(r.run_id || "");
      if (!rid || seen[rid]) return;
      seen[rid] = true;
      var tag = r.scored ? "已评分" : "未评分";
      opts.push('<option value="' + A.esc(rid) + '">' +
        A.esc(rid + " · " + (r.model || "unknown") + " [" + tag + "]") + "</option>");
    });
    (scoredRuns || []).forEach(function (r) {
      var rid = String(r.run_id || "");
      if (!rid || seen[rid]) return;
      seen[rid] = true;
      opts.push('<option value="' + A.esc(rid) + '">' +
        A.esc(rid + " · " + (r.model || "unknown") + " [已评分]") + "</option>");
    });
    sel.innerHTML = opts.join("");
    if (cur && Array.from(sel.options).some(function (o) { return o.value === cur; })) {
      sel.value = cur;
    } else {
      sel.value = "";
    }
  }

  function chunkVerdictBadge(reward) {
    var score = Number(reward || 0);
    if (score > 0) {
      return '<span class="badge ok">绿牌奖励</span>';
    }
    if (score < 0) {
      return '<span class="badge err" style="background:rgba(220,38,38,0.12);color:#b91c1c;border-color:rgba(220,38,38,0.3)">红牌惩罚</span>';
    }
    return '<span class="badge">中性</span>';
  }

  function renderRewardScoring(data) {
    if (!data) return;
    populateRewardRunSelect(data.available_runs, data.scored_runs, data.selected_run_id || "");

    var stateEl = A.el("rewardScoreState");
    var banner = A.el("rewardSummaryBanner");
    var titleEl = A.el("rewardRunTitle");
    var metricsEl = A.el("rewardMetricsLine");
    var goodEl = A.el("rewardGoodCount");
    var badEl = A.el("rewardBadCount");
    var totalEl = A.el("rewardTotalScore");
    var imgEl = A.el("rewardPreviewImg");
    var emptyEl = A.el("rewardPreviewEmpty");
    var openLink = A.el("btnOpenRewardImg");
    var tableWrap = A.el("rewardChunkTableWrap");
    var tbody = A.q("#rewardChunkTable tbody");

    var scoredCount = (data.scored_runs || []).length;
    var availCount = (data.available_runs || []).length;
    var selected = data.selected || null;

    if (stateEl) {
      stateEl.textContent = data.running
        ? "物理裁判正在分析顶视画面与双臂关节日志…"
        : ("已评分 " + scoredCount + " 局 / 可评分日志 " + availCount + " 局" +
          (selected ? (" · 当前展示 " + selected.run_id) : ""));
    }

    if (!selected) {
      var wantId = String(data.selected_run_id || "");
      if (banner) {
        banner.style.borderColor = "var(--border,#cbd5e1)";
        banner.style.background = "var(--bg-subtle,rgba(148,163,184,0.08))";
      }
      if (titleEl) {
        titleEl.textContent = wantId ? ("局次 " + wantId + " 尚未评分") : "暂无物理裁判评分结果";
      }
      if (metricsEl) {
        metricsEl.textContent = data.last_error
          ? ("上次打分失败：" + data.last_error)
          : "点击上方「运行物理裁判打分」即可自动检测包裹位移、计算红绿牌奖惩并生成对比拼图";
      }
      if (goodEl) goodEl.textContent = "0";
      if (badEl) badEl.textContent = "0";
      if (totalEl) {
        totalEl.textContent = "--";
        totalEl.style.color = "var(--text,#0f172a)";
      }
      if (imgEl) {
        imgEl.style.display = "none";
        imgEl.removeAttribute("src");
      }
      if (emptyEl) {
        emptyEl.style.display = "";
        emptyEl.textContent = wantId
          ? ("该局次（" + wantId + "）尚未打分，点击上方「运行物理裁判打分」即可生成红绿牌评分图与分数")
          : "暂无评分图，点击「运行物理裁判打分」对最新真机日志自动打分";
      }
      if (openLink) {
        openLink.style.display = "none";
        openLink.href = "#";
      }
      if (tableWrap) tableWrap.style.display = "none";
      if (tbody) tbody.innerHTML = "";
      return;
    }

    var totalScore = Number(selected.total_reward || 0);
    var scoreColor = totalScore > 0 ? "#15803d" : (totalScore < 0 ? "#b91c1c" : "#475569");
    if (banner) {
      banner.style.borderColor = totalScore > 0 ? "#16a34a" : (totalScore < 0 ? "#dc2626" : "var(--border,#cbd5e1)");
      banner.style.background = totalScore > 0
        ? "rgba(22,163,74,0.08)"
        : (totalScore < 0 ? "rgba(220,38,38,0.06)" : "var(--bg-subtle,rgba(148,163,184,0.08))");
    }
    if (titleEl) {
      titleEl.textContent = "局次 " + selected.run_id + " · 模型：" + (selected.model || "unknown");
    }
    if (metricsEl) {
      var dxText = selected.total_dx_px !== null && selected.total_dx_px !== undefined
        ? (formatSigned(selected.total_dx_px, 1) + " px（负值表示向左推进）")
        : "未检出有效首尾位移";
      metricsEl.textContent = "包裹检出率：" + (selected.detected_frames || 0) + " / " + (selected.num_reqs || 0) +
        " 帧 · 整局横向位移：" + dxText;
    }
    if (goodEl) goodEl.textContent = String(selected.good_chunks || 0);
    if (badEl) badEl.textContent = String(selected.bad_chunks || 0);
    if (totalEl) {
      totalEl.textContent = formatSigned(totalScore, 2);
      totalEl.style.color = scoreColor;
    }

    if (selected.preview_url && imgEl) {
      imgEl.src = selected.preview_url;
      imgEl.style.display = "block";
      if (emptyEl) emptyEl.style.display = "none";
      if (openLink) {
        openLink.href = selected.preview_url;
        openLink.style.display = "";
      }
    } else {
      if (imgEl) {
        imgEl.style.display = "none";
        imgEl.removeAttribute("src");
      }
      if (emptyEl) {
        emptyEl.style.display = "";
        emptyEl.textContent = "当前局次未生成拼图（可能是有效步骤缺少顶视图像）";
      }
      if (openLink) {
        openLink.style.display = "none";
        openLink.href = "#";
      }
    }

    var chunks = selected.chunks || [];
    if (tbody) {
      tbody.innerHTML = chunks.map(function (c) {
        var r = Number(c.reward || 0);
        var rColor = r > 0 ? "#15803d" : (r < 0 ? "#b91c1c" : "#475569");
        var stepNum = Number(c.chunk_idx || 0) + 1;
        var labelZh = c.label_zh || c.label || "-";
        return "<tr>" +
          "<td>第 " + stepNum + " 步</td>" +
          "<td>" + chunkVerdictBadge(r) + "</td>" +
          "<td>" + A.esc(labelZh) + "</td>" +
          '<td style="font-weight:700;font-variant-numeric:tabular-nums;color:' + rColor + '">' + A.esc(formatSigned(r, 1)) + "</td>" +
          "<td>" + A.esc(c.reason || "-") + "</td>" +
          "</tr>";
      }).join("");
    }
    if (tableWrap) {
      tableWrap.style.display = chunks.length ? "block" : "none";
    }
  }

  async function loadRewardScoring(runId) {
    try {
      var q = runId ? ("?run_id=" + encodeURIComponent(runId)) : "";
      var data = await A.api.get("/api/eval/reward-scoring/latest" + q);
      renderRewardScoring(data);
    } catch (e) {
      var stateEl = A.el("rewardScoreState");
      if (stateEl) stateEl.textContent = "读取评分失败：" + e.message;
    }
  }

  async function runRewardScoring() {
    if (rewardBusy) return;
    rewardBusy = true;
    var btn = A.el("btnRunRewardScore");
    var stateEl = A.el("rewardScoreState");
    var sel = A.el("rewardRunSelect");
    var targetRunId = sel ? String(sel.value || "") : "";
    if (btn) {
      btn.disabled = true;
      btn.textContent = "正在打分…";
    }
    if (stateEl) {
      stateEl.textContent = "正在运行物理裁判检测与打分，请稍候…";
    }
    try {
      var data = await A.api.post("/api/eval/reward-scoring/run", { run_id: targetRunId });
      renderRewardScoring(data);
      if (data && data.selected) {
        var s = data.selected;
        A.ok("物理裁判打分完成：" + s.run_id + " · 总分 " + formatSigned(s.total_reward, 2) +
          "（绿牌 " + s.good_chunks + " 段 / 红牌 " + s.bad_chunks + " 段）", "#evalAlert");
      }
    } catch (e) {
      if (stateEl) stateEl.textContent = "打分失败：" + e.message;
      A.err("物理裁判打分失败：" + e.message, "#evalAlert");
    } finally {
      rewardBusy = false;
      if (btn) {
        btn.disabled = false;
        btn.textContent = "运行物理裁判打分";
      }
    }
  }

  if (A.el("btnRunRewardScore")) {
    A.click("btnRunRewardScore", runRewardScoring);
  }
  if (A.el("btnRefreshRewardScore")) {
    A.click("btnRefreshRewardScore", function () {
      var sel = A.el("rewardRunSelect");
      loadRewardScoring(sel ? sel.value : "");
    });
  }
  if (A.el("rewardRunSelect")) {
    A.el("rewardRunSelect").addEventListener("change", function () {
      loadRewardScoring(this.value || "");
    });
  }
  if (A.el("rewardPreviewImg")) {
    A.el("rewardPreviewImg").addEventListener("click", function () {
      if (this.src) window.open(this.src, "_blank", "noopener");
    });
  }

  await loadConfig();
  await loadWaybillHistory();
  await loadRewardScoring();
  // pollVoiceStatus();
  var evalFormBinding = A.autosave.form('evalForm', 'eval', {
    apply: function (cfg) {
      A.fillForm(A.el('evalForm'), evalFormConfig((cfg && cfg.eval) || cfg));
      syncEvalModeUI();
    }
  });
  if (evalFormBinding && evalFormBinding.accept) evalFormBinding.accept();
  try {
    await A.autosave.preferences(['waybillCamSelect', 'chkAutoScanWaybill', 'chkIdleScanWaybill', 'logAuto'], 'eval');
  } catch (e) { /* ignore */ }
  A.autosave.onConfig(function(){A.commandPreview('eval','#workflowCommand');});
  A.commandPreview('eval','#workflowCommand');
  scanWaybillOnce(false);
})();
