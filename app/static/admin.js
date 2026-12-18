let adminPasscode = sessionStorage.getItem("healthtriage_admin_pass") || "";
let activeUserFilter = "";

function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

const gateEl = document.getElementById("admin-gate");
const appEl = document.getElementById("admin-app");
const codeInput = document.getElementById("admin-code-input");
const gateErr = document.getElementById("admin-gate-err");

async function tryLogin(code) {
  gateErr.style.display = "none";
  try {
    const resp = await fetch("/api/admin/auth", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ passcode: code }),
    });
    if (!resp.ok) throw new Error("Mã truy cập không đúng. Vui lòng thử lại.");
    adminPasscode = code;
    sessionStorage.setItem("healthtriage_admin_pass", code);
    gateEl.classList.add("hidden");
    appEl.classList.remove("hidden");
    await Promise.all([loadOverview(), loadChats(), loadUsers(), loadDocs()]);
  } catch (err) {
    gateErr.textContent = err.message;
    gateErr.style.display = "block";
    sessionStorage.removeItem("healthtriage_admin_pass");
  }
}

document.getElementById("admin-login-submit").addEventListener("click", () => tryLogin(codeInput.value.trim()));
codeInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter") tryLogin(codeInput.value.trim());
});
document.getElementById("admin-logout-btn").addEventListener("click", () => {
  sessionStorage.removeItem("healthtriage_admin_pass");
  adminPasscode = "";
  appEl.classList.add("hidden");
  gateEl.classList.remove("hidden");
  codeInput.value = "";
});

// Tab navigation
function switchAdminTab(tabId) {
  document.querySelectorAll(".nav-tab").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabId));
  document.querySelectorAll("main .screen").forEach((s) => s.classList.toggle("active", s.id === tabId));
}
document.querySelectorAll(".nav-tab").forEach((btn) => {
  btn.addEventListener("click", () => switchAdminTab(btn.dataset.tab));
});

// ---------------------------------------------------------------------------
// 1. Overview & Fine-tune Metrics
// ---------------------------------------------------------------------------
async function loadOverview() {
  const resp = await fetch("/api/admin/metrics", { headers: { "X-Admin-Passcode": adminPasscode } });
  if (!resp.ok) return;
  const data = await resp.json();
  const ov = data.overview_stats || {};

  document.getElementById("overview-kpi-grid").innerHTML = `
    <div class="metric-card">
      <div class="label-sm">Người dùng đã ghi nhận</div>
      <div class="metric-val">${ov.total_users ?? 0}</div>
      <div class="body-sm" style="color:var(--text-secondary);">Hồ sơ sức khỏe &amp; khách vãng lai</div>
    </div>
    <div class="metric-card">
      <div class="label-sm">Tổng lượt trò chuyện</div>
      <div class="metric-val">${ov.total_chats ?? 0}</div>
      <div class="body-sm" style="color:var(--status-danger);">🚨 ${ov.emergency_chats ?? 0} ca cảnh báo 115</div>
    </div>
    <div class="metric-card">
      <div class="label-sm">Phản hồi người dùng</div>
      <div class="metric-val">👍 ${ov.feedback_up ?? 0} / 👎 ${ov.feedback_down ?? 0}</div>
      <div class="body-sm" style="color:var(--text-secondary);">Theo dõi câu trả lời cần rà soát</div>
    </div>
    <div class="metric-card">
      <div class="label-sm">Kho Tri thức &amp; Dược thư</div>
      <div class="metric-val">${(data.total_chunks || 0).toLocaleString()}</div>
      <div class="body-sm" style="color:var(--text-secondary);">Đoạn phác đồ • ${data.total_drugs || 0} chuyên luận thuốc</div>
    </div>
  `;

  // Fine-tune comparison table
  const ft = data.finetune_metrics || {};
  const pre = ft.pre_finetune_metrics || {};
  const post = ft.post_finetune_metrics || {};
  const rows = [
    ["Recall@1 (Accuracy@1)", "val_medical_ir_cosine_recall@1", true],
    ["Recall@3 (Top-3 RAG)", "val_medical_ir_cosine_recall@3", true],
    ["Recall@5", "val_medical_ir_cosine_recall@5", true],
    ["Recall@10", "val_medical_ir_cosine_recall@10", true],
    ["MRR@10", "val_medical_ir_cosine_mrr@10", false],
    ["NDCG@10", "val_medical_ir_cosine_ndcg@10", false],
  ];
  const ftTbody = document.getElementById("finetune-compare-tbody");
  ftTbody.innerHTML = "";
  rows.forEach(([label, key, isPct]) => {
    const a = pre[key];
    const b = post[key];
    if (a == null || b == null) return;
    const diff = b - a;
    const fmt = (v) => (isPct ? `${(v * 100).toFixed(2)}%` : v.toFixed(4));
    const fmtDiff = isPct ? `+${(diff * 100).toFixed(2)}%` : `+${diff.toFixed(4)}`;
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><strong>${label}</strong></td>
      <td>${fmt(a)}</td>
      <td><strong style="color:var(--brand-primary);">${fmt(b)}</strong></td>
      <td><span class="badge-pill badge-safe">${fmtDiff}</span></td>
    `;
    ftTbody.appendChild(tr);
  });

  // Golden Set
  const gTbody = document.getElementById("golden-cases-tbody");
  gTbody.innerHTML = "";
  (data.golden_cases || []).forEach((c) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><strong>${esc(c.case_id)}</strong></td>
      <td>${esc(c.category)}</td>
      <td>${esc(c.risk_level)}</td>
      <td>${esc(c.query)}</td>
      <td class="body-sm" style="color:var(--text-secondary);">${esc((c.source_document_ids || []).join(", "))}</td>
    `;
    gTbody.appendChild(tr);
  });
}

document.getElementById("refresh-overview-btn").addEventListener("click", loadOverview);

// ---------------------------------------------------------------------------
// 2. Chat History Logs
// ---------------------------------------------------------------------------
async function loadChats() {
  const q = document.getElementById("chat-search-input").value.trim();
  const route = document.getElementById("chat-route-filter").value;
  const fb = document.getElementById("chat-fb-filter").value;
  const url = `/api/admin/chats?q=${encodeURIComponent(q)}&route=${encodeURIComponent(route)}&feedback=${encodeURIComponent(fb)}&user_id=${encodeURIComponent(activeUserFilter)}`;
  const resp = await fetch(url, { headers: { "X-Admin-Passcode": adminPasscode } });
  if (!resp.ok) return;
  const logs = await resp.json();

  const tbody = document.getElementById("admin-chats-tbody");
  tbody.innerHTML = "";
  if (!logs.length) {
    tbody.innerHTML = `<tr><td colspan="6" style="text-align:center;padding:24px;color:var(--text-secondary);">Chưa có lượt trò chuyện nào khớp bộ lọc.</td></tr>`;
    return;
  }

  logs.forEach((log) => {
    const tr = document.createElement("tr");
    tr.className = "clickable";
    const routeBadge =
      log.route === "EMERGENCY_RED_FLAG_115"
        ? `<span class="badge-pill badge-danger">🚨 Cấp cứu 115</span>`
        : log.route === "OUT_OF_SCOPE_TREND"
          ? `<span class="badge-pill badge-caution">Ngoài phạm vi</span>`
          : `<span class="badge-pill badge-info">Tư vấn RAG</span>`;
    const fbBadge =
      log.feedback === "up"
        ? `<span class="badge-pill badge-safe">👍 Hữu ích</span>`
        : log.feedback === "down"
          ? `<span class="badge-pill badge-danger">👎 Chưa tốt</span>`
          : `<span class="body-sm" style="color:var(--text-disabled);">—</span>`;
    const uName = log.full_name || (log.user_id === "GUEST" ? "Khách vãng lai" : log.user_id || "Khách");
    const uMeta = [log.age ? `${log.age}t` : "", log.gender].filter(Boolean).join(", ");
    tr.innerHTML = `
      <td class="body-sm">${esc((log.created_at || "").replace("T", " "))}</td>
      <td><strong>${esc(uName)}</strong>${uMeta ? `<div class="body-sm" style="color:var(--text-secondary);">${esc(uMeta)}</div>` : ""}</td>
      <td>${esc((log.query || "").slice(0, 120))}${(log.query || "").length > 120 ? "…" : ""}</td>
      <td>${routeBadge}</td>
      <td>${fbBadge}</td>
      <td class="body-sm">${((log.latency_ms || 0) / 1000).toFixed(1)}s</td>
    `;
    tr.addEventListener("click", () => openChatDetailModal(log));
    tbody.appendChild(tr);
  });
}

function openChatDetailModal(log) {
  const cits = (log.citations || [])
    .map((c, i) => `<li><strong>[${i + 1}]</strong> ${esc(c.document_title_vi || c.doc_id)} (Trang ${esc(c.page_range || "?")})</li>`)
    .join("");
  document.getElementById("chat-detail-body").innerHTML = `
    <div class="safety-warning safe body-sm">
      <strong>Người hỏi:</strong> ${esc(log.full_name || log.user_id || "Khách")}
      ${log.age ? ` • ${log.age} tuổi` : ""}
      ${log.gender ? ` • ${esc(log.gender)}` : ""}
      ${log.pregnancy_status && log.pregnancy_status !== "Không" ? ` • ${esc(log.pregnancy_status)}` : ""}
      ${log.underlying_conditions ? `<br/><strong>Bệnh nền / Dị ứng:</strong> ${esc(log.underlying_conditions)}` : ""}
    </div>
    <div><strong>Câu hỏi:</strong><div class="source-quote" style="margin-top:4px;">${esc(log.query)}</div></div>
    <div><strong>Câu trả lời của AI:</strong><div class="source-quote" style="margin-top:4px;white-space:pre-wrap;">${esc(log.answer)}</div></div>
    ${cits ? `<div><strong>Nguồn đã truy xuất:</strong><ul style="margin:6px 0 0 18px;">${cits}</ul></div>` : ""}
  `;
  document.getElementById("chat-detail-modal").classList.remove("hidden");
}
document.getElementById("close-chat-detail").addEventListener("click", () => {
  document.getElementById("chat-detail-modal").classList.add("hidden");
});
document.getElementById("chat-filter-btn").addEventListener("click", loadChats);
document.getElementById("chat-search-input").addEventListener("keydown", (e) => { if (e.key === "Enter") loadChats(); });
document.getElementById("clear-user-filter-btn").addEventListener("click", () => {
  activeUserFilter = "";
  document.getElementById("chat-user-filter-banner").style.display = "none";
  loadChats();
});

// ---------------------------------------------------------------------------
// 3. Users Management
// ---------------------------------------------------------------------------
async function loadUsers() {
  const q = document.getElementById("user-search-input").value.trim();
  const resp = await fetch(`/api/admin/users?q=${encodeURIComponent(q)}`, { headers: { "X-Admin-Passcode": adminPasscode } });
  if (!resp.ok) return;
  const users = await resp.json();
  const tbody = document.getElementById("admin-users-tbody");
  tbody.innerHTML = "";
  if (!users.length) {
    tbody.innerHTML = `<tr><td colspan="8" style="text-align:center;padding:24px;color:var(--text-secondary);">Chưa có người dùng nào được ghi nhận.</td></tr>`;
    return;
  }
  users.forEach((u) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td class="body-sm"><code>${esc(u.user_id)}</code></td>
      <td><strong>${esc(u.full_name || (u.skipped_profile ? "(Đã bỏ qua hồ sơ)" : "Ẩn danh"))}</strong></td>
      <td>${u.age ?? "—"}</td>
      <td>${esc(u.gender || "—")}</td>
      <td>${esc(u.pregnancy_status || "—")}</td>
      <td class="body-sm">${esc(u.underlying_conditions || "—")}</td>
      <td><strong>${u.chat_count || 0}</strong></td>
      <td><button class="btn btn-secondary btn-sm view-user-chats-btn">💬 Xem lịch sử</button></td>
    `;
    tr.querySelector(".view-user-chats-btn").addEventListener("click", () => {
      activeUserFilter = u.user_id;
      const banner = document.getElementById("chat-user-filter-banner");
      document.getElementById("chat-user-filter-text").textContent = `Đang lọc lịch sử trò chuyện của: ${u.full_name || u.user_id}`;
      banner.style.display = "flex";
      switchAdminTab("tab-chats");
      loadChats();
    });
    tbody.appendChild(tr);
  });
}
document.getElementById("user-search-btn").addEventListener("click", loadUsers);
document.getElementById("user-search-input").addEventListener("keydown", (e) => { if (e.key === "Enter") loadUsers(); });

// ---------------------------------------------------------------------------
// 4. Medical Documents Management (Edit + Add Text + Upload PDF)
// ---------------------------------------------------------------------------
async function loadDocs() {
  const q = document.getElementById("doc-search-input").value.trim();
  const resp = await fetch(`/api/admin/docs?q=${encodeURIComponent(q)}`, { headers: { "X-Admin-Passcode": adminPasscode } });
  if (!resp.ok) return;
  const docs = await resp.json();
  const tbody = document.getElementById("admin-docs-tbody");
  tbody.innerHTML = "";
  docs.forEach((d) => {
    const tr = document.createElement("tr");
    const isPdf = (d.filename || "").toLowerCase().endsWith(".pdf");
    tr.innerHTML = `
      <td class="body-sm"><code>${esc(d.doc_id)}</code></td>
      <td><strong>${esc(d.document_title_vi)}</strong>${d.is_custom ? ` <span class="badge-pill badge-safe">Bổ sung</span>` : ""}</td>
      <td class="body-sm">${esc(d.specialty)}</td>
      <td>${d.chunk_count}</td>
      <td style="display:flex;gap:6px;flex-wrap:wrap;">
        <button class="btn btn-secondary btn-sm edit-doc-btn">✏️ Sửa</button>
        ${isPdf ? `<a href="/api/pdf/${encodeURIComponent(d.filename)}" target="_blank" rel="noopener" class="btn btn-ghost btn-sm">📄 PDF</a>` : ""}
      </td>
    `;
    tr.querySelector(".edit-doc-btn").addEventListener("click", () => {
      document.getElementById("edit-doc-id").value = d.doc_id;
      document.getElementById("edit-doc-title").value = d.document_title_vi;
      document.getElementById("edit-doc-specialty").value = d.specialty;
      document.getElementById("edit-doc-modal").classList.remove("hidden");
    });
    tbody.appendChild(tr);
  });
}
document.getElementById("doc-search-btn").addEventListener("click", loadDocs);
document.getElementById("doc-search-input").addEventListener("keydown", (e) => { if (e.key === "Enter") loadDocs(); });

// Edit doc modal
document.getElementById("cancel-edit-doc").addEventListener("click", () => {
  document.getElementById("edit-doc-modal").classList.add("hidden");
});
document.getElementById("save-edit-doc").addEventListener("click", async () => {
  const docId = document.getElementById("edit-doc-id").value;
  const title = document.getElementById("edit-doc-title").value.trim();
  const spec = document.getElementById("edit-doc-specialty").value.trim();
  const resp = await fetch(`/api/admin/docs/${encodeURIComponent(docId)}`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ passcode: adminPasscode, document_title_vi: title, specialty: spec }),
  });
  if (resp.ok) {
    document.getElementById("edit-doc-modal").classList.add("hidden");
    await loadDocs();
    alert("Đã cập nhật tên tài liệu và chuyên khoa thành công!");
  } else {
    alert("Cập nhật thất bại.");
  }
});

// Add Text modal
const addTextModal = document.getElementById("add-text-modal");
const addTextStatus = document.getElementById("add-text-status");
document.getElementById("open-add-text-btn").addEventListener("click", () => {
  addTextStatus.style.display = "none";
  addTextModal.classList.remove("hidden");
});
document.getElementById("cancel-add-text").addEventListener("click", () => addTextModal.classList.add("hidden"));
document.getElementById("submit-add-text").addEventListener("click", async () => {
  const title = document.getElementById("add-text-title").value.trim();
  const spec = document.getElementById("add-text-spec").value.trim();
  const content = document.getElementById("add-text-content").value.trim();
  if (!title || content.length < 40) {
    alert("Vui lòng nhập tên tài liệu và nội dung tối thiểu 40 ký tự.");
    return;
  }
  addTextStatus.textContent = "⏳ Đang chia đoạn & mã hoá bằng e5_base_finetuned vào FAISS...";
  addTextStatus.style.display = "block";
  const resp = await fetch("/api/admin/docs/add-text", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ passcode: adminPasscode, document_title_vi: title, specialty: spec || "Đa khoa", content }),
  });
  if (resp.ok) {
    const res = await resp.json();
    addTextModal.classList.add("hidden");
    document.getElementById("add-text-title").value = "";
    document.getElementById("add-text-content").value = "";
    await Promise.all([loadDocs(), loadOverview()]);
    alert(`Đã nạp thành công tài liệu ${res.doc_id} (${res.added_chunks} đoạn) vào kho tri thức!`);
  } else {
    addTextStatus.textContent = "❌ Lỗi khi nạp tài liệu.";
  }
});

// Upload PDF modal
const uploadPdfModal = document.getElementById("upload-pdf-modal");
const uploadPdfStatus = document.getElementById("upload-pdf-status");
document.getElementById("open-upload-pdf-btn").addEventListener("click", () => {
  uploadPdfStatus.style.display = "none";
  uploadPdfModal.classList.remove("hidden");
});
document.getElementById("cancel-upload-pdf").addEventListener("click", () => uploadPdfModal.classList.add("hidden"));
document.getElementById("submit-upload-pdf").addEventListener("click", async () => {
  const fileEl = document.getElementById("upload-pdf-file");
  const file = fileEl.files && fileEl.files[0];
  if (!file) {
    alert("Vui lòng chọn file PDF.");
    return;
  }
  const title = document.getElementById("upload-pdf-title").value.trim() || file.name.replace(/\.pdf$/i, "");
  const spec = document.getElementById("upload-pdf-spec").value.trim() || "Đa khoa";

  uploadPdfStatus.textContent = "⏳ Đang đọc PDF & mã hoá vào FAISS (có thể mất vài giây)...";
  uploadPdfStatus.style.display = "block";

  const reader = new FileReader();
  reader.onload = async () => {
    const b64 = String(reader.result).split(",")[1];
    const resp = await fetch("/api/admin/docs/upload-pdf", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        passcode: adminPasscode,
        filename: file.name,
        document_title_vi: title,
        specialty: spec,
        pdf_base64: b64,
      }),
    });
    if (resp.ok) {
      const res = await resp.json();
      uploadPdfModal.classList.add("hidden");
      fileEl.value = "";
      await Promise.all([loadDocs(), loadOverview()]);
      alert(`Đã tải lên & nạp thành công ${res.filename} (${res.added_chunks} đoạn) vào FAISS!`);
    } else {
      uploadPdfStatus.textContent = "❌ Không thể trích xuất hoặc nạp PDF này.";
    }
  };
  reader.readAsDataURL(file);
});

// Auto-login if passcode cached in sessionStorage
if (adminPasscode) {
  tryLogin(adminPasscode);
}
