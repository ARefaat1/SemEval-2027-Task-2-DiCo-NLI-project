(() => {
  const keyInput = document.getElementById("apiKey");
  const savedKey = sessionStorage.getItem("tagtree_api_key");
  if (savedKey) keyInput.value = savedKey;
  keyInput.addEventListener("input", () => {
    sessionStorage.setItem("tagtree_api_key", keyInput.value.trim());
  });

  function esc(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function getHeaders() {
    const k = keyInput.value.trim();
    return {
      "Content-Type": "application/json",
      "X-API-Key": k,
    };
  }

  function setPill(el, text, cls) {
    el.textContent = text;
    el.className = `pill ${cls}`;
  }

  async function refreshStatus() {
    const overall = document.getElementById("overallMode");
    try {
      const resp = await fetch("/api/v1/status", { headers: getHeaders() });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({}));
        setPill(overall, `Status: HTTP ${resp.status} (${err.detail || "error"})`, "err");
        return;
      }
      const d = await resp.json();
      setPill(
        overall,
        d.mode === "ensemble"
          ? `Ensemble Active (${d.replica_id})`
          : `DEGRADED FALLBACK (${d.replica_id})`,
        d.mode === "ensemble" ? "ok" : "warn"
      );
      setPill(
        document.getElementById("shardDeberta"),
        `DeBERTa ×5: ${d.shards.deberta.ready ? "UP" : "DOWN"}`,
        d.shards.deberta.ready ? "ok" : "err"
      );
      setPill(
        document.getElementById("shardRoberta"),
        `RoBERTa ×5: ${d.shards.roberta.ready ? "UP" : "DOWN"}`,
        d.shards.roberta.ready ? "ok" : "err"
      );
      setPill(
        document.getElementById("shardModernbert"),
        `ModernBERT ×5: ${d.shards.modernbert.ready ? "UP" : "DOWN"}`,
        d.shards.modernbert.ready ? "ok" : "err"
      );
      setPill(
        document.getElementById("infraStatus"),
        `Redis: ${d.redis_ok ? "UP" : "DOWN"} · Postgres: ${d.database_ok ? "UP" : "DOWN"}`,
        d.redis_ok && d.database_ok ? "ok" : "warn"
      );
    } catch (e) {
      setPill(overall, "Status: Network error", "err");
    }
  }

  document.getElementById("checkStatusBtn").addEventListener("click", refreshStatus);

  document.querySelectorAll(".chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.getElementById("tagA").value = btn.dataset.a;
      document.getElementById("tagB").value = btn.dataset.b;
    });
  });

  document.getElementById("singleForm").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const btn = document.getElementById("classifyBtn");
    const errBox = document.getElementById("singleError");
    const degBanner = document.getElementById("degradedBanner");
    const resBox = document.getElementById("singleResult");

    errBox.classList.add("hidden");
    degBanner.classList.add("hidden");
    btn.disabled = true;
    btn.textContent = "Classifying...";

    try {
      const resp = await fetch("/api/v1/classify", {
        method: "POST",
        headers: getHeaders(),
        body: JSON.stringify({
          text1: document.getElementById("tagA").value,
          text2: document.getElementById("tagB").value,
          bypass_cache: document.getElementById("bypassCache").checked,
        }),
      });
      const data = await resp.json();
      if (!resp.ok) {
        errBox.textContent = `Error ${resp.status}: ${data.detail || JSON.stringify(data)}`;
        errBox.classList.remove("hidden");
        resBox.classList.add("hidden");
        return;
      }

      if (data.degraded) {
        document.getElementById("degradedReason").textContent = data.degraded_reason || "Model unavailable";
        degBanner.classList.remove("hidden");
      }

      document.getElementById("resAction").textContent = data.tag_action;
      document.getElementById("resSummary").textContent = data.action_summary;
      document.getElementById("resLabel").textContent = data.label;
      document.getElementById("resConf").textContent = `${(data.confidence * 100).toFixed(1)}% confidence`;

      const meta = [
        `Source: ${data.model_source}`,
        `Cache: ${data.cache_hit ? "HIT" : "MISS"}`,
        `Latency: ${data.latency_ms} ms`,
        `Replica: ${data.replica_id}`,
      ];
      if (data.shard_latencies_ms) {
        const s = data.shard_latencies_ms;
        meta.push(`Shards (ms): D=${s.deberta} R=${s.roberta} M=${s.modernbert}`);
      }
      document.getElementById("resMeta").innerHTML = meta
        .map((m) => `<span class="meta-tag">${m}</span>`)
        .join("");

      const probsEl = document.getElementById("resProbs");
      probsEl.innerHTML = Object.entries(data.probabilities)
        .map(([lbl, p]) => {
          const pct = (p * 100).toFixed(1);
          return `<div class="prob-item">
            <span>${lbl}</span>
            <div class="bar-bg"><div class="bar-fill" style="width:${pct}%"></div></div>
            <span>${pct}%</span>
          </div>`;
        })
        .join("");

      resBox.classList.remove("hidden");
    } catch (e) {
      errBox.textContent = `Request failed: ${e.message}`;
      errBox.classList.remove("hidden");
    } finally {
      btn.disabled = false;
      btn.textContent = "Classify Pair";
    }
  });

  document.getElementById("batchForm").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const errBox = document.getElementById("batchError");
    const jobBox = document.getElementById("jobStatusBox");
    const hint = document.getElementById("jobHint");
    const btn = document.getElementById("batchBtn");
    errBox.classList.add("hidden");

    const lines = document
      .getElementById("batchInput")
      .value.split("\n")
      .map((l) => l.trim())
      .filter(Boolean);
    const pairs = [];
    for (const line of lines) {
      const parts = line.split("|");
      if (parts.length !== 2 || !parts[0].trim() || !parts[1].trim()) {
        errBox.textContent = `Invalid line (expected 'Tag A | Tag B'): ${line}`;
        errBox.classList.remove("hidden");
        return;
      }
      pairs.push({ text1: parts[0].trim(), text2: parts[1].trim() });
    }

    btn.disabled = true;
    hint.textContent = "Submitting job...";
    try {
      const resp = await fetch("/api/v1/jobs", {
        method: "POST",
        headers: getHeaders(),
        body: JSON.stringify({ pairs }),
      });
      const job = await resp.json();
      if (!resp.ok) {
        errBox.textContent = `Error ${resp.status}: ${job.detail || JSON.stringify(job)}`;
        errBox.classList.remove("hidden");
        return;
      }

      jobBox.classList.remove("hidden");
      hint.textContent = `Job ${job.job_id.slice(0, 8)} queued...`;

      for (let i = 0; i < 60; i++) {
        await new Promise((r) => setTimeout(r, 1000));
        const poll = await fetch(`/api/v1/jobs/${job.job_id}`, { headers: getHeaders() });
        if (!poll.ok) break;
        const st = await poll.json();
        document.getElementById("jobMeta").textContent =
          `Job ${st.job_id.slice(0, 8)} · Status: ${st.status.toUpperCase()} · ` +
          `${st.completed_pairs}/${st.total_pairs} pairs · Degraded: ${st.degraded_count}`;

        const tbody = document.querySelector("#jobTable tbody");
        tbody.innerHTML = (st.results || [])
          .map(
            (r) => `<tr>
              <td>${esc(r.text1)}</td>
              <td>${esc(r.text2)}</td>
              <td><code>${esc(r.tag_action)}</code></td>
              <td>${esc(r.label)} (${(r.confidence * 100).toFixed(0)}%)</td>
              <td>${r.degraded ? "DEGRADED" : r.cache_hit ? "CACHED" : "ENSEMBLE"}</td>
            </tr>`
          )
          .join("");

        if (st.status === "completed" || st.status === "failed") {
          hint.textContent = `Job ${st.status}.`;
          break;
        }
      }
    } catch (e) {
      errBox.textContent = `Batch submission failed: ${e.message}`;
      errBox.classList.remove("hidden");
    } finally {
      btn.disabled = false;
    }
  });
})();
