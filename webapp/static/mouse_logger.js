(() => {
  const pad = document.getElementById("pad");
  const ctx = pad.getContext("2d");
  const hmCanvas = document.getElementById("heatmap");
  const hmCtx = hmCanvas.getContext("2d");
  const counter = document.getElementById("counter");
  const resultBox = document.getElementById("result");
  const btnAnalyze = document.getElementById("btn-analyze");
  const btnBot = document.getElementById("btn-bot");
  const btnClear = document.getElementById("btn-clear");

  let events = [];
  let t0 = null;
  let isDown = false;
  let prevPt = null;

  function relPos(e) {
    const rect = pad.getBoundingClientRect();
    const scaleX = pad.width / rect.width;
    const scaleY = pad.height / rect.height;
    return {
      x: Math.max(0, Math.round((e.clientX - rect.left) * scaleX)),
      y: Math.max(0, Math.round((e.clientY - rect.top) * scaleY)),
    };
  }

  function record(state, button, x, y) {
    const now = performance.now();
    if (t0 === null) t0 = now;
    events.push({
      ts_ms: Math.round(now - t0),
      button,
      state,
      x,
      y,
      viewport_w: pad.width,
      viewport_h: pad.height,
    });
    counter.textContent = `Events: ${events.length}`;
    if (prevPt) {
      ctx.strokeStyle = isDown ? "#2563eb" : "#9ca3af";
      ctx.lineWidth = isDown ? 2 : 1;
      ctx.beginPath();
      ctx.moveTo(prevPt.x, prevPt.y);
      ctx.lineTo(x, y);
      ctx.stroke();
    }
    prevPt = { x, y };
  }

  pad.addEventListener("mousedown", (e) => {
    isDown = true;
    const { x, y } = relPos(e);
    record("Pressed", "Left", x, y);
  });

  pad.addEventListener("mousemove", (e) => {
    const { x, y } = relPos(e);
    record(isDown ? "Drag" : "Move", isDown ? "Left" : "NoButton", x, y);
  });

  window.addEventListener("mouseup", (e) => {
    if (!isDown) return;
    isDown = false;
    const { x, y } = relPos(e);
    record("Released", "Left", x, y);
  });

  btnClear.addEventListener("click", () => {
    events = [];
    t0 = null;
    prevPt = null;
    isDown = false;
    ctx.clearRect(0, 0, pad.width, pad.height);
    hmCtx.clearRect(0, 0, hmCanvas.width, hmCanvas.height);
    counter.textContent = "Events: 0";
    resultBox.style.display = "none";
  });

  btnBot.addEventListener("click", () => {
    btnClear.click();
    let ts = 0;
    const strokes = [
      [30, 40, 400, 280],
      [400, 280, 60, 260],
      [60, 260, 380, 50],
    ];
    for (const [x0, y0, x1, y1] of strokes) {
      const steps = 35;
      for (let i = 0; i < steps; i++) {
        const u = i / (steps - 1);
        const x = Math.round(x0 + (x1 - x0) * u);
        const y = Math.round(y0 + (y1 - y0) * u);
        const state = i === steps - 1 ? "Released" : "Move";
        events.push({ ts_ms: ts, button: "NoButton", state, x, y, viewport_w: pad.width, viewport_h: pad.height });
        ts += 15;
      }
      ctx.strokeStyle = "#dc2626";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(x0, y0);
      ctx.lineTo(x1, y1);
      ctx.stroke();
    }
    counter.textContent = `Events: ${events.length} (Bot tuyến tính)`;
  });

  function renderHeatmap(cells) {
    hmCtx.clearRect(0, 0, hmCanvas.width, hmCanvas.height);
    if (!cells.length) return;
    const maxCnt = Math.max(...cells.map((c) => c.count));
    const cw = hmCanvas.width / 50;
    const ch = hmCanvas.height / 50;
    for (const c of cells) {
      const alpha = Math.max(0.15, c.count / maxCnt);
      hmCtx.fillStyle = `rgba(220, 38, 38, ${alpha})`;
      hmCtx.fillRect(c.x * cw, c.y * ch, Math.ceil(cw), Math.ceil(ch));
    }
  }

  btnAnalyze.addEventListener("click", async () => {
    btnAnalyze.disabled = true;
    btnAnalyze.textContent = "Đang chạy PySpark...";
    try {
      const resp = await fetch("/api/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ events }),
      });
      const data = await resp.json();
      if (!resp.ok) {
        alert(data.error || "Lỗi phân tích");
        return;
      }
      renderHeatmap(data.heatmap_cells);
      const rowsHtml = data.actions
        .map((a) => `<tr><td>${a.action_id}</td><td>${a.n_points}</td><td>${a.dur_ms} ms</td><td>${a.straightness}</td><td><b>${a.prediction}</b> (${a.bot_prob})</td></tr>`)
        .join("");
      resultBox.innerHTML = `
        <div><b>Kết luận:</b> ${data.verdict}</div>
        <div>Session: <code>${data.session_id}</code> · Events: ${data.total_events} · Actions: ${data.num_actions} (Human: ${data.human_actions}, Bot: ${data.bot_actions})</div>
        ${rowsHtml ? `<table><tr><th>Action</th><th>Điểm</th><th>Thời lượng</th><th>Độ thẳng</th><th>Dự đoán</th></tr>${rowsHtml}</table>` : ""}
      `;
      resultBox.style.display = "block";
    } finally {
      btnAnalyze.disabled = false;
      btnAnalyze.textContent = "Phân tích bằng PySpark";
    }
  });
})();
