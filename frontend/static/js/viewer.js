/* 已录制数据集查看：相机视频 + 状态/动作曲线 */
(async function () {
  "use strict";
  var A = window.APP;
  await A.init({ active: "viewer", title: "数据查看", subtitle: "回放已录制数据集" });

  var S = { repo: "", episodes: [], cameras: [], data: null, from: 0, to: 0, raf: null, media:[],playing:false,request:0,duration:0,preview:null,epLength:0,fps:30,trimPreview:null, position:0 };
  var COLORS = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#0aa5a5", "#f032e6"];
  var descriptionInput = A.el("episodeDescription");
  var descriptionStatus = A.el("descriptionStatus");
  var replayEpisode = A.el("btnReplayEpisode");
  var editTarget = null;
  var confirmDescription = false;
  var descriptionSave = A.autosave.bind({
    id: "episode-description",
    root: "#episodeDescriptionForm",
    read: function () {
      return editTarget ? {
        repo_id: editTarget.repo, episode: editTarget.episode.episode_index,
        token: editTarget.episode.description_token, description: descriptionInput.value.trim(),
        confirm: confirmDescription
      } : {};
    },
    write: async function (_, payload) {
      var target = editTarget;
      descriptionStatus.textContent = "正在保存…";
      try {
        if (!payload.description) throw new Error("请填写本集任务描述");
        var saved = await A.api.post("/api/dataset/view/episode-description", payload);
        target.episode.tasks = [saved.description];
        target.episode.description_edited = true;
        target.episode.description_stale = false;
        renderDescriptionProgress();
        updateEpisodeMeta(target.episode);
        if (descriptionInput.value.trim() === payload.description) {
          try { sessionStorage.removeItem(draftKey(target)); } catch (error) {}
          descriptionStatus.textContent = "已保存";
        } else {
          descriptionStatus.textContent = "等待保存…";
        }
      } catch (error) {
        descriptionStatus.textContent = "保存失败，草稿仍在输入框中：" + error.message;
        throw error;
      }
    }
  });

  function draftKey(target) {
    return "rebot.viewer.description:" + target.repo + ":" + target.episode.description_token;
  }

  function renderDescriptionProgress() {
    var count = S.episodes.filter(function (item) { return item.description_edited; }).length;
    A.el("descriptionCount").textContent = S.episodes.length ? "已编辑 " + count + " / " + S.episodes.length + " 集" : "";
    A.el("descriptionApply").disabled = !count;
    A.el("descriptionApply").textContent = count ? "应用 " + count + " 集描述" : "应用到数据集";
    Array.from(A.el("vEp").options).forEach(function (option, index) {
      var item = S.episodes[index];
      option.textContent = "第 " + item.episode_index + " 集 · " + item.length + " 帧" +
        (item.description_edited ? " · 已编辑" : (item.description_stale ? " · 待确认" : ""));
    });
  }

  function openDescription(episode) {
    editTarget = episode ? { repo: S.repo, episode: episode } : null;
    confirmDescription = false;
    descriptionInput.value = episode ? (episode.tasks || []).join(" / ") : "";
    descriptionInput.disabled = A.el("descriptionSave").disabled = !episode;
    var index = S.episodes.indexOf(episode);
    A.el("descriptionPrev").disabled = index <= 0;
    A.el("descriptionNext").disabled = index < 0 || index >= S.episodes.length - 1;
    descriptionStatus.textContent = !episode ? "请先选择回合" : episode.description_stale
      ? "回合数据已变化，请核对画面并重新填写描述"
      : episode.description_edited ? "已保存" : "原始任务描述，修改后自动保存";
    descriptionSave.accept();
    if (!editTarget) return;
    try {
      var draft = sessionStorage.getItem(draftKey(editTarget));
      if (draft !== null && draft.trim() !== descriptionInput.value.trim()) {
        descriptionInput.value = draft;
        descriptionStatus.textContent = "已恢复未保存的草稿";
        descriptionSave.changed();
      }
    } catch (error) {}
  }

  function updateEpisodeMeta(episode) {
    A.el("vMeta").textContent = "任务：" + (episode.tasks || []).join(" / ") + " · " +
      episode.length + " 帧" + (S.data ? " · " + S.data.fps + " fps" : "");
  }

  descriptionInput.addEventListener("input", function () {
    if (!editTarget) return;
    try {
      var key = draftKey(editTarget);
      if (descriptionSave.dirty) sessionStorage.setItem(key, descriptionInput.value);
      else sessionStorage.removeItem(key);
    } catch (error) {}
    descriptionStatus.textContent = descriptionSave.dirty ? "等待保存…" : "描述未变更";
  });
  A.el("episodeDescriptionForm").addEventListener("submit", function (event) {
    event.preventDefault();
    if (editTarget && !editTarget.episode.description_edited) confirmDescription = true;
    A.action(function () { return descriptionSave.flush(); }, "#viewerAlert");
  });
  A.click("descriptionApply", function () {
    A.action(async function () {
      if (!S.repo) throw new Error("请先选择数据集");
      await descriptionSave.flush();
      var count = S.episodes.filter(function (item) { return item.description_edited; }).length;
      if (!count) throw new Error("没有待应用的任务描述");
      if (!await A.confirm(
        "即将把 " + count + " 集的描述写入数据集 " + S.repo +
        "。\n\n会更新 meta/tasks.parquet、episodes 元数据和帧 task_index；" +
        "原始文件会保存到 meta/.rebot_description_backup/。\n\n确认继续？",
        { title: "应用任务描述到数据集" }
      )) return;
      var result = await A.api.post("/api/dataset/view/apply-descriptions", {
        repo_id: S.repo, confirm: true
      });
      A.ok("已将 " + result.applied + " 集描述写入数据集，并保留备份", "#viewerAlert");
      await loadEpisodes();
    }, "#viewerAlert");
  });

  function fmt(t) { return (Number(t) || 0).toFixed(2) + "s"; }

  async function loadDatasets() {
    replayEpisode.disabled = true;
    var r = await A.api.get("/api/datasets");
    var list = (r.datasets || []).filter(function (d) { return (d.episodes || 0) > 0; });
    var sel = A.el("vRepo");
    sel.innerHTML = list.map(function (d) {
      return '<option value="' + A.esc(d.repo_id) + '">' + A.esc(d.repo_id) +
        "（" + d.episodes + " 集）</option>";
    }).join("");
    if (!list.length) { A.el("vMeta").textContent = "还没有录制过数据集"; return; }
    var q = new URLSearchParams(location.search).get("repo");
    var savedRepo = "";
    try { savedRepo = localStorage.getItem("rebot.viewer.repo") || ""; } catch (e) {}
    if (q && list.some(function (d) { return d.repo_id === q; })) sel.value = q;
    else if (savedRepo && list.some(function (d) { return d.repo_id === savedRepo; })) sel.value = savedRepo;
    if (!sel.value) sel.selectedIndex = 0;
    await loadEpisodes();
  }

  async function loadEpisodes(selectedEpisode) {
    replayEpisode.disabled = true;
    stopVideos();
    openDescription(null);
    S.repo = A.el("vRepo").value;
    if (!S.repo) return;
    try { localStorage.setItem("rebot.viewer.repo", S.repo); } catch (e) {}
    var request=++S.request;
    var r = await A.api.get("/api/dataset/view/episodes?repo_id=" + encodeURIComponent(S.repo));
    if(request!==S.request)return;
    S.episodes = r.episodes || [];
    S.cameras = r.cameras || [];
    var sel = A.el("vEp");
    sel.innerHTML = S.episodes.map(function (e) {
      return '<option value="' + e.episode_index + '"></option>';
    }).join("");
    renderDescriptionProgress();
    if (S.episodes.some(function (episode) { return episode.episode_index === selectedEpisode; })) {
      sel.value = String(selectedEpisode);
    }
    if(S.episodes.length)await loadEpisode();
    else{A.el('videos').textContent='所选数据集还没有可查看的剧集';A.el('vCameraCount').textContent='0 路';}
  }

  async function loadEpisode() {
    replayEpisode.disabled = true;
    stopVideos();var request=++S.request;
    A.el('videos').textContent='正在加载本集的相机视频…';A.el('vTime').textContent='等待视频元数据';
    ['btnPlay','btnPause','btnRestart','vSeek'].forEach(function(id){A.el(id).disabled=true;});
    var idx = Number(A.el("vEp").value);
    var e = S.episodes.filter(function (x) { return x.episode_index === idx; })[0];
    if (!e) return;
    S.data = null;
    openDescription(e);
    updateEpisodeMeta(e);
    var data = await A.api.get("/api/dataset/view/episode?repo_id=" +
      encodeURIComponent(S.repo) + "&episode=" + idx);
    if(request!==S.request)return;S.data=data;
    replayEpisode.disabled = false;
    S.cameras = Object.keys(e.cameras || {});
    var box = A.el("videos");
    box.innerHTML = "";
    S.duration=e.length/(S.data.fps||30);
    A.el('vCameraCount').textContent=S.cameras.length+' 路已录制相机';
    S.from = 1e9; S.to = 0;
    S.cameras.forEach(function (cam) {
      var c = e.cameras[cam];
      if(Number.isFinite(c.from)&&Number.isFinite(c.to)){S.from=Math.min(S.from,c.from);S.to=Math.max(S.to,c.to);}
      // 后端转成 H.264 小片段，避免 AV1 + 逐段 seek 造成的卡顿
      var url = "/api/dataset/view/clip?repo_id=" + encodeURIComponent(S.repo) +
        "&camera=" + encodeURIComponent(cam) + "&chunk=" + c.chunk + "&file=" + c.file +
        "&start=" + c.from + "&end=" + c.to + "&episode=" + idx;
      var wrap = document.createElement("article");wrap.className='viewer-camera';
      wrap.innerHTML='<header><strong>'+A.esc(cam.replace('observation.images.',''))+'</strong><button class="btn subtle sm" type="button">放大</button></header><div class="viewer-video"></div><p class="hint" role="status">正在加载本路视频，首次查看需转码…</p>';
      box.appendChild(wrap);
      var note=wrap.querySelector('p'),expand=wrap.querySelector('button');
      if(c.available===false){note.textContent=c.error||'本集没有这一路相机的视频';expand.disabled=true;return;}
      var v=document.createElement('video');v.muted=true;v.playsInline=true;v.preload='metadata';v.setAttribute('aria-label',cam);wrap.querySelector('.viewer-video').appendChild(v);S.media.push(v);
      v.addEventListener('loadedmetadata',function(){if (request !== S.request) return;note.textContent=v.videoWidth+' × '+v.videoHeight+' · '+fmt(v.duration);seekVideo(v,S.position);if(S.playing)playVideo(v);updateTrimUI();});
      v.addEventListener('error',function(){note.textContent='本路视频加载失败，请检查文件或重新加载；其他相机仍可播放';expand.disabled=true;updateTrimUI();});
      v.addEventListener('waiting',function(){note.textContent='正在缓冲本路画面…';});
      v.addEventListener('playing',function(){note.textContent='正在同步播放';});
      v.src=url;expand.onclick=function(){enlarge(v,cam,wrap.querySelector('.viewer-video'));};
      v.addEventListener("timeupdate", updateTime);
      v.addEventListener("seeked", updateTime);
    });
    updateEpisodeMeta(e);
    A.el("vSeek").value = 0;
    ['btnPlay','btnPause','btnRestart','vSeek'].forEach(function(id){A.el(id).disabled=!S.media.length;});
    resetTrimControls(e.length, S.data.fps || 30);
    drawCharts();
    updateTime();
  }

  function resetTrimControls(length, fps) {
    S.epLength = Number(length) || 0;
    S.fps = Number(fps) || 30;
    S.trimPreview = null;
    S.position = 0;
    A.el("vSeek").max = Math.max(0, S.epLength - 1);
    A.el("vSeek").value = 0;
    var sIn = A.el("trimStartFrame"), eIn = A.el("trimEndFrame");
    if (!sIn || !eIn) return;
    var maxF = Math.max(0, S.epLength - 1);
    sIn.min = 0; sIn.max = maxF; sIn.value = 0;
    eIn.min = 0; eIn.max = maxF; eIn.value = maxF;
    updateTrimUI();
  }

  function trimRange() {
    var start = A.el("trimStartFrame").valueAsNumber;
    var end = A.el("trimEndFrame").valueAsNumber;
    var max = S.epLength - 1;
    var valid = Number.isInteger(start) && Number.isInteger(end) &&
      start >= 0 && start <= end && end <= max;
    return { start: start, end: end, max: max, valid: valid };
  }

  function masterVideo() {
    return S.media.find(function (video) { return !video.error && video.readyState >= 1; });
  }

  function updateTrimUI() {
    var r = trimRange(), available = Boolean(masterVideo());
    var keep = r.valid ? r.end - r.start + 1 : 0;
    var changed = r.valid && (r.start > 0 || r.end < r.max);
    A.el("trimStartTime").textContent = Number.isFinite(r.start) ? "(" + fmt(r.start / S.fps) + ")" : "";
    A.el("trimEndTime").textContent = Number.isFinite(r.end) ? "(" + fmt(r.end / S.fps) + ")" : "";
    A.el("trimSummary").textContent = !S.epLength ? "" : !r.valid ? "请输入有效的起止帧" :
      "保留 " + keep + " / " + S.epLength + " 帧 · " + fmt(keep / S.fps) +
      (keep < 10 ? " · 至少保留 10 帧才能保存" : "");
    var selection = A.el("trimSelection");
    selection.hidden = !r.valid;
    if (r.valid) {
      var left = r.start / S.epLength * 100;
      selection.style.left = left + "%";
      selection.style.width = keep / S.epLength * 100 + "%";
    }
    ["trimStartFrame", "trimEndFrame", "btnResetTrim"].forEach(function (id) {
      A.el(id).disabled = !S.epLength;
    });
    ["btnPrevFrame", "btnNextFrame", "btnSetTrimStart", "btnSetTrimEnd"].forEach(function (id) {
      A.el(id).disabled = !available;
    });
    ["btnJumpTrimStart", "btnJumpTrimEnd", "btnPreviewTrim", "trimLoop"].forEach(function (id) {
      A.el(id).disabled = !available || !r.valid;
    });
    A.el("btnApplyTrim").disabled = !changed || keep < 10;
    drawCharts();
    updateTime();
  }

  function currentFrameIndex() {
    var video = masterVideo();
    var time = video ? video.currentTime : S.position;
    return Math.max(0, Math.min(S.epLength - 1, Math.floor(time * S.fps + 0.0001)));
  }

  function vids() { return S.media; }
  function pausePlayback() {
    S.playing = false;
    S.trimPreview = null;
    cancelAnimationFrame(S.raf);
    vids().forEach(function (v) { v.pause(); });
  }

  function stopVideos(){
    ++S.request;
    pausePlayback();
    if(S.preview){var preview=S.preview;preview.close();preview.remove();S.preview=null;}
    S.media.forEach(function(v){v.removeAttribute('src');v.load();});S.media=[];
    S.data = null;
    resetTrimControls(0, 30);
  }
  function enlarge(video,name,home){
    var doc=window.top.document,dialog=doc.createElement('dialog'),marker=document.createElement('span');
    marker.hidden=true;home.insertBefore(marker,video);dialog.className='viewer-preview-dialog';
    dialog.innerHTML='<header><h2></h2><button class="btn subtle" type="button" aria-label="关闭放大画面">×</button></header><div></div>';
    dialog.querySelector('h2').textContent=name.replace('observation.images.','');dialog.querySelector('div').appendChild(video);doc.body.appendChild(dialog);S.preview=dialog;
    dialog.querySelector('button').onclick=function(){dialog.close();};dialog.onclick=function(e){if(e.target===dialog)dialog.close();};
    dialog.addEventListener('close',function(){if(marker.isConnected){marker.parentNode.insertBefore(video,marker);marker.remove();if(S.playing)video.play().catch(function(){});}dialog.remove();if(S.preview===dialog)S.preview=null;});dialog.showModal();if(S.playing)video.play().catch(function(){});
  }

  function updateTime() {
    var v = masterVideo();
    if (!v) return;
    var frame = currentFrameIndex();
    A.el("vTime").textContent = "第 " + frame + " 帧 · " + fmt(v.currentTime) +
      " / " + fmt(S.duration) + (S.trimPreview ? " · 剪辑预览" : "");
    A.el("vSeek").value = frame;
  }

  function drawChart(id, rows) {
    var cv = A.el(id);
    if (!cv || !rows || !rows.length) return;
    var dpr = window.devicePixelRatio || 1;
    var w = cv.clientWidth || 600, h = cv.clientHeight || 180;
    cv.width = w * dpr; cv.height = h * dpr;
    var g = cv.getContext("2d");
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, w, h);
    var pad = { l: 40, r: 8, t: 8, b: 18 };
    var min = Infinity, max = -Infinity;
    rows.forEach(function (r) {
      r.forEach(function (v) { if (v < min) min = v; if (v > max) max = v; });
    });
    if (!isFinite(min)) { min = -1; max = 1; }
    if (max - min < 1e-6) { max = min + 1; }
    g.strokeStyle = "#e3e9f0"; g.lineWidth = 1;
    for (var i = 0; i <= 4; i++) {
      var y = pad.t + (h - pad.t - pad.b) * i / 4;
      g.beginPath(); g.moveTo(pad.l, y); g.lineTo(w - pad.r, y); g.stroke();
    }
    var cols = rows[0].length;
    for (var d = 0; d < cols; d++) {
      g.strokeStyle = COLORS[d % COLORS.length];
      g.lineWidth = 1.4;
      g.beginPath();
      rows.forEach(function (r, x) {
        var px = pad.l + (x / Math.max(1, rows.length - 1)) * (w - pad.l - pad.r);
        var py = h - pad.b - ((r[d] - min) / (max - min)) * (h - pad.t - pad.b);
        if (x === 0) g.moveTo(px, py); else g.lineTo(px, py);
      });
      g.stroke();
    }
    g.fillStyle = "#6b7a90"; g.font = "11px sans-serif";
    g.fillText(min.toFixed(1), 4, h - pad.b);
    g.fillText(max.toFixed(1), 4, pad.t + 10);
    var r = trimRange();
    if (S.epLength > 1 && r.valid) {
      var plotW = w - pad.l - pad.r;
      var xStart = pad.l + (r.start / (S.epLength - 1)) * plotW;
      var xEnd = pad.l + (r.end / (S.epLength - 1)) * plotW;
      g.fillStyle = "rgba(148, 163, 184, 0.24)";
      if (r.start > 0) g.fillRect(pad.l, pad.t, Math.max(0, xStart - pad.l), h - pad.t - pad.b);
      if (r.end < S.epLength - 1) g.fillRect(xEnd, pad.t, Math.max(0, pad.l + plotW - xEnd), h - pad.t - pad.b);
      if (r.start > 0 || r.end < S.epLength - 1) {
        g.strokeStyle = "#2563eb"; g.lineWidth = 1.5;
        [xStart, xEnd].forEach(function (xm) {
          g.beginPath(); g.moveTo(xm, pad.t); g.lineTo(xm, h - pad.b); g.stroke();
        });
      }
    }
  }

  function drawCharts() {
    if (!S.data) return;
    drawChart("stateChart", S.data.state);
    drawChart("actionChart", S.data.action);
  }

  function seekVideo(video, time) {
    if (video.error || video.readyState < 1) return;
    var end = Number.isFinite(video.duration) ? video.duration : S.duration;
    video.currentTime = Math.max(0, Math.min(end - 0.001, time));
  }

  function seekTo(time) {
    S.position = time;
    vids().forEach(function (video) { seekVideo(video, time); });
    updateTime();
  }

  function showFrame(frame) {
    pausePlayback();
    frame = Math.min(S.epLength - 1, Math.max(0, frame));
    seekTo((frame + 0.5) / S.fps);
  }

  function afterDescriptionSave(action) {
    A.action(async function () {
      try {
        await descriptionSave.flush();
      } catch (error) {
        if (editTarget) {
          A.el("vRepo").value = editTarget.repo;
          A.el("vEp").value = editTarget.episode.episode_index;
        }
        throw error;
      }
      await action();
    }, "#viewerAlert");
  }
  A.change("vRepo", function () { afterDescriptionSave(loadEpisodes); });
  A.change("vEp", function () { afterDescriptionSave(loadEpisode); });
  A.click("btnReplayEpisode", function () {
    A.action(async function () {
      var repo = A.el("vRepo").value;
      var selection = A.el("vEp").value;
      var episode = Number(selection);
      if (!repo || repo !== S.repo || !selection || !editTarget ||
          editTarget.episode.episode_index !== episode || replayEpisode.disabled) {
        throw new Error("请先选择并加载要回放的回合");
      }
      var request = S.request;
      replayEpisode.disabled = true;
      try {
        await A.api.post("/api/dataset/replay", { repo_id: repo, episode: episode, half_speed: A.el("viewerReplaySpeed").value === "half", lead_frames: Number(A.el("viewerReplayLead").value) || 0 });
        A.ok("已启动第 " + episode + " 集的真机回放", "#viewerAlert");
      } finally {
        if (request === S.request) replayEpisode.disabled = false;
      }
    }, "#viewerAlert");
  });
  function stepEpisode(step) {
    var select = A.el("vEp");
    var index = select.selectedIndex + step;
    if (index < 0 || index >= select.options.length) return;
    select.selectedIndex = index;
    afterDescriptionSave(loadEpisode);
  }
  A.click("descriptionPrev", function () { stepEpisode(-1); });
  A.click("descriptionNext", function () { stepEpisode(1); });
  A.click("btnReload", function () {
    afterDescriptionSave(loadDatasets);
  });
  function exportCurrentViewer(mode) {
    if (!S.repo) { A.toast("请先选择数据集", "warn"); return; }
    var url = "/api/dataset/export?repo_id=" + encodeURIComponent(S.repo) + "&mode=" + encodeURIComponent(mode || "all");
    var a = document.createElement("a");
    a.href = url;
    a.download = S.repo.replace(/[^A-Za-z0-9._-]+/g, "_") + (mode === "videos" ? "_videos.zip" : "_full.zip");
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    A.ok("正在打包下载：" + S.repo + "（" + (mode === "videos" ? "仅视频 MP4" : "完整数据+视频") + "）", "#viewerAlert");
  }
  if (A.el("btnExportViewerAll")) {
    A.click("btnExportViewerAll", function () {
      afterDescriptionSave(function () { exportCurrentViewer("all"); });
    });
  }
  if (A.el("btnExportViewerVid")) {
    A.click("btnExportViewerVid", function () { exportCurrentViewer("videos"); });
  }
  function playVideo(video) {
    if (!video.error && video.readyState >= 1) {
      video.play().catch(function (error) {
        if (S.playing && error.name !== "AbortError") {
          A.setAlert("#viewerAlert", "部分视频暂不能播放：" + error.message, "warn");
        }
      });
    }
  }

  function playVideos(range) {
    var master = masterVideo();
    if (!master) return;
    cancelAnimationFrame(S.raf);
    S.playing = true;
    S.trimPreview = range;
    if (range) seekTo(range.start / S.fps);
    else if (master.ended) seekTo(0);
    vids().forEach(playVideo);

    function sync() {
      if (!S.playing) return;
      var video = masterVideo();
      if (!video) { pausePlayback(); return; }
      if (range && (video.ended || video.currentTime >= (range.end + 1) / S.fps)) {
        if (!A.el("trimLoop").checked) {
          showFrame(range.end);
          return;
        }
        seekTo(range.start / S.fps);
        vids().forEach(playVideo);
      } else if (video.ended) {
        pausePlayback();
        updateTime();
        return;
      } else {
        S.position = video.currentTime;
        vids().forEach(function (other) {
          if (other !== video && Math.abs(other.currentTime - S.position) > 0.12) {
            seekVideo(other, S.position);
          }
        });
      }
      updateTime();
      S.raf = requestAnimationFrame(sync);
    }
    S.raf = requestAnimationFrame(sync);
  }

  A.click("btnPlay", function () { playVideos(null); });
  A.click("btnPause", function () { pausePlayback(); updateTime(); });
  ["trimStartFrame", "trimEndFrame"].forEach(function (id) {
    A.el(id).addEventListener("input", function () {
      if (S.trimPreview) pausePlayback();
      updateTrimUI();
    });
  });
  A.click("btnSetTrimStart", function () {
    pausePlayback();
    A.el("trimStartFrame").value = currentFrameIndex();
    updateTrimUI();
  });
  A.click("btnSetTrimEnd", function () {
    pausePlayback();
    A.el("trimEndFrame").value = currentFrameIndex();
    updateTrimUI();
  });
  A.click("btnPrevFrame", function () { showFrame(currentFrameIndex() - 1); });
  A.click("btnNextFrame", function () { showFrame(currentFrameIndex() + 1); });
  A.click("btnJumpTrimStart", function () { showFrame(trimRange().start); });
  A.click("btnJumpTrimEnd", function () { showFrame(trimRange().end); });
  A.click("btnResetTrim", function () {
    pausePlayback();
    A.el("trimStartFrame").value = 0;
    A.el("trimEndFrame").value = S.epLength - 1;
    updateTrimUI();
  });
  A.click("btnPreviewTrim", function () {
    var range = trimRange();
    if (range.valid) playVideos(range);
  });
  if (A.el("btnApplyTrim")) {
    A.click("btnApplyTrim", function () {
      A.action(async function () {
        var request = S.request, repo = S.repo, idx = Number(A.el("vEp").value);
        var r = trimRange(), keep = r.end - r.start + 1;
        await descriptionSave.flush();
        if (request !== S.request) return;
        if (!r.valid || keep < 10) throw new Error("保留帧数不能少于 10 帧");
        if (r.start === 0 && r.end === r.max) throw new Error("起止帧未修改");
        pausePlayback();
        updateTime();
        if (!(await A.confirm(
          "将第 " + idx + " 集从 " + S.epLength + " 帧剪辑为 " + keep + " 帧（保留第 " + r.start + "–" + r.end + " 帧）？\n\n" +
          "不重编码视频，原元数据和数据会自动备份到 meta/.rebot_trim_backup/。",
          { title: "剪辑本集" }
        )) || request !== S.request) return;
        var res = await A.api.post("/api/dataset/view/trim-episode", {
          repo_id: repo, episode: idx, start_frame: r.start, end_frame: r.end, confirm: true
        });
        A.ok("第 " + idx + " 集已剪辑：" + res.old_length + " → " + res.new_length + " 帧（已备份）", "#viewerAlert");
        if (request === S.request) await loadEpisodes(idx);
      }, "#viewerAlert");
    });
  }
  A.click("btnDelEp", function () {
    A.action(async function () {
      await descriptionSave.flush();
      var idx = Number(A.el("vEp").value);
      if (!(await A.confirm("删除第 " + idx + " 集？删除后不可恢复。\n" +
        "如果只是个别帧动作错了，建议重新录这一集。", { title: "删除剧集" }))) return;
      var box = A.blocking("正在删除第 " + idx + " 集，请勿操作页面…", { title: "删除剧集" });
      try {
        await A.api.post("/api/dataset/delete-episode",
          { repo_id: S.repo, episode: idx, confirm: true });
        for (var i = 0; i < 120; i++) {
          await new Promise(function (r) { setTimeout(r, 1000); });
          var st = await A.api.get("/api/status");
          if (!st.running) break;
          box.set("正在删除第 " + idx + " 集（已等待 " + (i + 1) + " 秒）…");
        }
        box.close();
        A.ok("第 " + idx + " 集已删除，列表已刷新", "#viewerAlert");
        await loadEpisodes();
      } catch (e) {
        box.close();
        A.toast(e.message, "err");
      }
    }, "#viewerAlert");
  });
  A.click("btnRestart", function () { showFrame(0); });
  A.el("vSeek").addEventListener("input", function () {
    showFrame(Number(this.value));
  });

  try { await A.autosave.preferences(['viewerReplaySpeed', 'viewerReplayLead'], 'viewer'); } catch (e) { /* ignore */ }
  loadDatasets().catch(function (e) {
    A.setAlert(A.el("viewerAlert"), "加载失败：" + e.message, "err");
  });
  window.addEventListener('pagehide',stopVideos);
})();
