/* HealthTriage AI — Patient-First Frontend Controller */

const state = {
  lastCitations: [],
  triageGroups: [],
  currentTriageGroup: null,
  triageStep: 0,
  triageAnswers: {},
  drugFilterStatus: "ALL",
  adminPasscode: "",
};

// Bản đồ tên tiếng Việt ngắn gọn + Icon cho 14 nhóm triệu chứng (KHÔNG hiện mã SYM_xx cho bệnh nhân)
const SYMPTOM_FRIENDLY_LABELS = {
  SYM_01_FEVER: { icon: "🤒", label: "Sốt" },
  SYM_02_COUGH_RESPIRATORY: { icon: "😷", label: "Ho & Đau họng" },
  SYM_03_ABDOMINAL_PAIN_DYSPEPSIA: { icon: "🤢", label: "Đau bụng & Dạ dày" },
  SYM_04_DIARRHEA_VOMITING: { icon: "💧", label: "Tiêu chảy & Nôn" },
  SYM_05_HEADACHE_DIZZINESS: { icon: "🤕", label: "Đau đầu & Chóng mặt" },
  SYM_06_CHEST_PALPITATION_BP: { icon: "❤️", label: "Ngực & Huyết áp" },
  SYM_07_MUSCULOSKELETAL_JOINT_PAIN: { icon: "🦴", label: "Đau xương khớp" },
  SYM_08_DERMATOLOGY_ALLERGY: { icon: "🩹", label: "Da liễu & Ngứa" },
  SYM_09_URINARY_RENAL: { icon: "🚽", label: "Tiểu buốt / Tiết niệu" },
  SYM_10_ENT_ORAL_EYE: { icon: "👂", label: "Tai Mũi Họng & Mắt" },
  SYM_11_OBGYN_WOMEN_HEALTH: { icon: "🤰", label: "Sản Phụ khoa" },
  SYM_12_PEDIATRIC_CARE: { icon: "👶", label: "Triệu chứng Trẻ em" },
  SYM_13_ENDOCRINE_METABOLIC: { icon: "🩸", label: "Tiểu đường & Nội tiết" },
  SYM_14_GENERAL_MEDICATION_INQUIRY: { icon: "💊", label: "Hỏi về Thuốc" },
};

// Gợi ý chọn nhanh cho 6 bước OPQRST để người đang ốm chỉ cần bấm 1 chạm
const OPQRST_QUICK_OPTIONS = {
  O_onset: ["Mới hôm nay", "1–3 ngày nay", "Trên 3 ngày", "Khởi phát đột ngột", "Tăng dần từ từ"],
  P_provocation_palliation: ["Đỡ khi nghỉ ngơi", "Tăng khi ăn no / đồ cay", "Tăng khi vận động", "Không giảm sau khi dùng thuốc"],
  Q_quality: ["Mức độ nhẹ, âm ỉ", "Đau quặn từng cơn", "Nóng rát / khó chịu nhiều", "Kèm mệt mỏi toàn thân"],
  R_region_localizing: ["Khu trú một chỗ rõ ràng", "Lan sang vùng xung quanh", "Toàn thân"],
  S_severity_associated: ["Nhẹ (1–3/10)", "Trung bình (4–6/10)", "Nặng (7–10/10)", "Không có dấu hiệu nguy hiểm", "Có kèm sốt cao / nôn nhiều"],
  T_time_patient_context: ["Người lớn khỏe mạnh", "Trẻ em / Trẻ nhỏ", "Đang mang thai / Cho con bú", "Người cao tuổi (>60)", "Có bệnh nền (Huyết áp, Tiểu đường, Gan/Thận)"],
};

// ---------------------------------------------------------------------------
// 1. Safe Markdown Renderer (Loại bỏ hoàn toàn ### và ** thô)
// ---------------------------------------------------------------------------
function escapeHtml(str) {
  return String(str || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

function renderMarkdownSafe(mdText) {
  const safe = escapeHtml(mdText);
  const lines = safe.split("\n");
  let html = "";
  let inList = false;

  for (let rawLine of lines) {
    let line = rawLine.trim();
    if (!line) {
      if (inList) { html += "</ul>"; inList = false; }
      continue;
    }
    // Bỏ dấu ### thô ở đầu dòng tiêu đề
    line = line.replace(/^#{1,4}\s+/, "<strong>") + (/^#{1,4}\s+/.test(line) ? "</strong>" : "");
    // Chuyển **in đậm** và *in nghiêng*
    line = line.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
    line = line.replace(/\*(.+?)\*/g, "<em>$1</em>");

    if (/^[-•*]\s+/.test(line)) {
      if (!inList) { html += "<ul>"; inList = true; }
      html += `<li>${line.replace(/^[-•*]\s+/, "")}</li>`;
    } else {
      if (inList) { html += "</ul>"; inList = false; }
      html += `<p>${line}</p>`;
    }
  }
  if (inList) html += "</ul>";
  return html;
}

// ---------------------------------------------------------------------------
// 2. Emergency 115 Helper (Works cleanly on both Desktop & Mobile)
// ---------------------------------------------------------------------------
function handleEmergencyCall115() {
  if (navigator.clipboard) {
    navigator.clipboard.writeText("115").catch(() => {});
  }
  alert("🚨 SỐ CẤP CỨU Y TẾ KHẨN CẤP: 115\n\nNếu bạn đang dùng máy tính, hãy dùng điện thoại gọi ngay 115 hoặc nhờ người thân đưa đến Khoa Cấp cứu gần nhất!\n(Đã sao chép số 115 vào bộ nhớ tạm.)");
}

// ---------------------------------------------------------------------------
// 3. Onboarding Consent & Theme Toggle
// ---------------------------------------------------------------------------
const consentModal = document.getElementById("onboarding-modal");
const consentCheckbox = document.getElementById("consent-checkbox");
const acceptConsentBtn = document.getElementById("accept-consent-btn");

if (localStorage.getItem("healthtriage_consent") === "true") {
  consentModal.classList.add("hidden");
}
consentCheckbox.addEventListener("change", () => {
  acceptConsentBtn.disabled = !consentCheckbox.checked;
});
acceptConsentBtn.addEventListener("click", () => {
  localStorage.setItem("healthtriage_consent", "true");
  consentModal.classList.add("hidden");
  if (!sessionStorage.getItem("healthtriage_profile_done")) {
    openUserProfileModal();
  }
});

const themeBtn = document.getElementById("theme-toggle-btn");
themeBtn.addEventListener("click", () => {
  const html = document.documentElement;
  const isDark = html.getAttribute("data-theme") === "dark";
  html.setAttribute("data-theme", isDark ? "light" : "dark");
  themeBtn.textContent = isDark ? "🌙 Tối" : "☀️ Sáng";
});

// ---------------------------------------------------------------------------
// 4. Screen Navigation & Optional User Profile Intake
// ---------------------------------------------------------------------------
function switchScreen(screenId) {
  document.querySelectorAll(".nav-tab").forEach((b) => b.classList.toggle("active", b.dataset.screen === screenId));
  document.querySelectorAll(".screen").forEach((s) => s.classList.toggle("active", s.id === screenId));
}
document.querySelectorAll(".nav-tab").forEach((btn) => {
  btn.addEventListener("click", () => switchScreen(btn.dataset.screen));
});

const userProfileModal = document.getElementById("user-profile-modal");
const openProfileBtn = document.getElementById("open-profile-btn");
const profNameEl = document.getElementById("prof-name");
const profAgeEl = document.getElementById("prof-age");
const profGenderEl = document.getElementById("prof-gender");
const profPregEl = document.getElementById("prof-pregnancy");
const profCondEl = document.getElementById("prof-conditions");

function getSavedUserProfile() {
  try {
    return JSON.parse(sessionStorage.getItem("healthtriage_user_profile") || "null");
  } catch {
    return null;
  }
}

function updateProfilePill() {
  const p = getSavedUserProfile();
  if (p && p.full_name) {
    openProfileBtn.textContent = `👤 ${p.full_name}${p.age ? ` (${p.age}t)` : ""}`;
  } else if (p && p.age) {
    openProfileBtn.textContent = `👤 Hồ sơ (${p.age}t${p.gender ? ", " + p.gender : ""})`;
  } else {
    openProfileBtn.textContent = "👤 Hồ sơ";
  }
}

function resetToNewUserSession(showModal = true) {
  sessionStorage.removeItem("healthtriage_user_profile");
  sessionStorage.removeItem("healthtriage_profile_done");
  localStorage.removeItem("healthtriage_user_profile");
  localStorage.removeItem("healthtriage_profile_done");
  profNameEl.value = "";
  profAgeEl.value = "";
  profGenderEl.value = "";
  profPregEl.value = "Không";
  profCondEl.value = "";
  updateProfilePill();
  if (typeof initWelcomeMessage === "function") {
    initWelcomeMessage();
  }
  if (showModal) {
    userProfileModal.classList.remove("hidden");
  }
}

function openUserProfileModal() {
  const p = getSavedUserProfile();
  if (p) {
    profNameEl.value = p.full_name || "";
    profAgeEl.value = p.age ?? "";
    profGenderEl.value = p.gender || "";
    profPregEl.value = p.pregnancy_status || "Không";
    profCondEl.value = p.underlying_conditions || "";
  } else {
    profNameEl.value = "";
    profAgeEl.value = "";
    profGenderEl.value = "";
    profPregEl.value = "Không";
    profCondEl.value = "";
  }
  userProfileModal.classList.remove("hidden");
}

async function saveUserProfile(skipped = false) {
  const existing = getSavedUserProfile();
  const payload = {
    user_id: existing?.user_id || null,
    full_name: skipped ? (existing?.full_name || "") : profNameEl.value.trim(),
    age: skipped ? (existing?.age ?? null) : (profAgeEl.value ? parseInt(profAgeEl.value, 10) : null),
    gender: skipped ? (existing?.gender || "") : profGenderEl.value,
    pregnancy_status: skipped ? (existing?.pregnancy_status || "Không") : profPregEl.value,
    underlying_conditions: skipped ? (existing?.underlying_conditions || "") : profCondEl.value.trim(),
    skipped_profile: skipped,
  };
  try {
    const resp = await fetch("/api/user/profile", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (resp.ok) {
      const saved = await resp.json();
      sessionStorage.setItem("healthtriage_user_profile", JSON.stringify(saved));
    }
  } catch {
    sessionStorage.setItem("healthtriage_user_profile", JSON.stringify(payload));
  }
  sessionStorage.setItem("healthtriage_profile_done", "true");
  updateProfilePill();
  userProfileModal.classList.add("hidden");
}

openProfileBtn.addEventListener("click", openUserProfileModal);
document.getElementById("close-profile-modal").addEventListener("click", () => userProfileModal.classList.add("hidden"));
document.getElementById("skip-profile-btn").addEventListener("click", () => saveUserProfile(true));
document.getElementById("save-profile-btn").addEventListener("click", () => saveUserProfile(false));
document.getElementById("new-user-profile-btn").addEventListener("click", () => resetToNewUserSession(true));

// Tự động phát hiện khi server được Ctrl+C và khởi động lại -> mở phiên người dùng mới
async function syncServerBootSession() {
  try {
    const resp = await fetch("/api/session/boot");
    if (resp.ok) {
      const { boot_id } = await resp.json();
      const prevBoot = sessionStorage.getItem("healthtriage_boot_id");
      if (prevBoot !== boot_id) {
        sessionStorage.setItem("healthtriage_boot_id", boot_id);
        resetToNewUserSession(localStorage.getItem("healthtriage_consent") === "true");
        return;
      }
    }
  } catch {}
  updateProfilePill();
  if (localStorage.getItem("healthtriage_consent") === "true" && !sessionStorage.getItem("healthtriage_profile_done")) {
    openUserProfileModal();
  }
}
syncServerBootSession();

// ---------------------------------------------------------------------------
// 5. SourceDrawer (With Readable Document Title + Direct PDF Link)
// ---------------------------------------------------------------------------
const sourceDrawer = document.getElementById("source-drawer");
const drawerBody = document.getElementById("drawer-body");
document.getElementById("close-drawer-btn").addEventListener("click", () => {
  sourceDrawer.classList.remove("open");
});

function openSourceDrawer(citations, highlightIdx = 0) {
  drawerBody.innerHTML = "";
  (citations || []).forEach((ch, i) => {
    const firstPage = String(ch.page_range || "1").split("-")[0];
    const pdfUrl = `/api/pdf/${encodeURIComponent(ch.filename)}#page=${firstPage}`;
    const card = document.createElement("div");
    card.className = "source-card";
    if (i === highlightIdx) {
      card.style.borderColor = "var(--brand-primary)";
      card.style.borderWidth = "2px";
    }
    card.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
        <span class="label-sm" style="color:var(--brand-primary);">Nguồn [${i + 1}] • Trang ${ch.page_range || "?"}</span>
        <a href="${pdfUrl}" target="_blank" rel="noopener" class="btn btn-secondary btn-sm">📄 Mở PDF gốc</a>
      </div>
      <div class="label-md">${escapeHtml(ch.document_title_vi || ch.topic_title)}</div>
      <div class="body-sm" style="color:var(--text-secondary);">${escapeHtml(ch.specialty)} • ${escapeHtml(ch.section_title)}</div>
      <div class="source-quote">${escapeHtml(ch.content)}</div>
    `;
    drawerBody.appendChild(card);
  });
  sourceDrawer.classList.add("open");
}

// ---------------------------------------------------------------------------
// 6. ChatScreen (Markdown Rendered + Copy + Feedback + Streaming)
// ---------------------------------------------------------------------------
const chatArea = document.getElementById("chat-area");
const chatInput = document.getElementById("chat-input");
const sendBtn = document.getElementById("send-btn");

function initWelcomeMessage() {
  chatArea.innerHTML = `
    <div class="chat-message assistant">
      <div class="avatar assistant">H+</div>
      <div class="message-bubble">
        <div class="md-body body-md">
          <p>Xin chào! Tôi là <strong>HealthTriage AI</strong>. Bạn có thể mô tả triệu chứng sức khỏe hoặc tra cứu thông tin an toàn về thuốc.</p>
          <p>Mỗi câu trả lời đều kèm <strong>nút xem nguồn trích dẫn Bộ Y tế</strong> để bạn kiểm chứng trực tiếp tài liệu gốc.</p>
        </div>
        <div class="safety-warning safe body-sm">
          🛡️ Hệ thống tự động cảnh báo khi phát hiện dấu hiệu cần cấp cứu 115 và không tự ý khuyên dùng thuốc kê đơn.
        </div>
      </div>
    </div>
  `;
}

document.getElementById("new-chat-btn").addEventListener("click", () => {
  initWelcomeMessage();
  sourceDrawer.classList.remove("open");
});

function appendUserMessage(text) {
  const msg = document.createElement("div");
  msg.className = "chat-message user";
  msg.innerHTML = `
    <div class="avatar user">Bạn</div>
    <div class="message-bubble"><div class="body-md"></div></div>
  `;
  msg.querySelector(".body-md").textContent = text;
  chatArea.appendChild(msg);
  chatArea.scrollTop = chatArea.scrollHeight;
}

function appendAssistantLoading() {
  const msg = document.createElement("div");
  msg.className = "chat-message assistant";
  msg.innerHTML = `
    <div class="avatar assistant">H+</div>
    <div class="message-bubble">
      <div class="body-md" style="color:var(--text-secondary);">
        Đang kiểm tra dấu hiệu an toàn và tra cứu tài liệu Bộ Y tế
        <span class="typing-dot">.</span><span class="typing-dot">.</span><span class="typing-dot">.</span>
      </div>
    </div>
  `;
  chatArea.appendChild(msg);
  chatArea.scrollTop = chatArea.scrollHeight;
  return msg;
}

function buildActionRow(rawTextGetter, latencyText, logIdGetter) {
  const row = document.createElement("div");
  row.className = "action-row";
  row.innerHTML = `
    <div style="display:flex;gap:6px;align-items:center;">
      <button class="btn btn-ghost btn-sm copy-btn">📋 Sao chép</button>
      <button class="btn btn-ghost btn-sm fb-good">👍 Hữu ích</button>
      <button class="btn btn-ghost btn-sm fb-bad">👎 Chưa tốt</button>
    </div>
    <span class="body-sm meta-latency" style="color:var(--text-disabled);">${latencyText}</span>
  `;
  const copyBtn = row.querySelector(".copy-btn");
  copyBtn.addEventListener("click", () => {
    navigator.clipboard?.writeText(rawTextGetter());
    copyBtn.textContent = "✓ Đã chép";
    setTimeout(() => (copyBtn.textContent = "📋 Sao chép"), 1500);
  });
  const sendFb = async (val, btn, label) => {
    btn.textContent = label;
    const lid = logIdGetter && logIdGetter();
    if (lid) {
      fetch("/api/chat/feedback", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ log_id: lid, feedback: val }),
      }).catch(() => {});
    }
  };
  row.querySelector(".fb-good").addEventListener("click", (e) => sendFb("up", e.target, "👍 Cảm ơn!"));
  row.querySelector(".fb-bad").addEventListener("click", (e) => sendFb("down", e.target, "👎 Đã ghi nhận"));
  return row;
}

async function sendChatQuery(customText = null) {
  const query = (customText ?? chatInput.value).trim();
  if (!query) return;
  chatInput.value = "";
  sendBtn.disabled = true;
  appendUserMessage(query);
  const loader = appendAssistantLoading();

  try {
    const savedProfile = getSavedUserProfile();
    state.chatHistory = state.chatHistory || [];
    const recentHistory = state.chatHistory.slice(-6);
    const resp = await fetch("/api/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query,
        top_k: 3,
        user_id: savedProfile?.user_id || null,
        history: recentHistory,
        only_patient_safe: true,
      }),
    });

    const reader = resp.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";
    let streamTextEl = null;
    let streamLatencyEl = null;
    let streamCitContainer = null;
    let pendingChunks = [];
    let currentLogId = null;
    let accumulatedText = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const parts = buffer.split("\n\n");
      buffer = parts.pop() || "";

      for (const part of parts) {
        const line = part.trim();
        if (!line.startsWith("data:")) continue;
        const evt = JSON.parse(line.slice(5).trim());

        if (evt.type === "final") {
          loader.remove();
          const rf = evt.red_flag_details || {};
          const msg = document.createElement("div");
          msg.className = "chat-message assistant";
          msg.innerHTML = `
            <div class="avatar assistant">H+</div>
            <div class="message-bubble">
              <div class="emergency-banner">
                <div class="emergency-banner-header">🚨 CẢNH BÁO CẤP CỨU Y KHOA — GỌI 115 NGAY</div>
                <div class="label-md">${escapeHtml(rf.clinical_name || "Phát hiện dấu hiệu nguy hiểm")}</div>
                <div class="body-md">${escapeHtml(rf.immediate_action_vi || evt.answer)}</div>
                <div class="emergency-actions">
                  <button class="btn btn-danger btn-md" onclick="handleEmergencyCall115()">📞 Gọi 115 Ngay</button>
                  <button class="btn btn-secondary btn-md" onclick="switchScreen('emergency-screen')">Xem hướng dẫn sơ cứu</button>
                </div>
              </div>
            </div>
          `;
          chatArea.appendChild(msg);
          chatArea.scrollTop = chatArea.scrollHeight;
        } else if (evt.type === "meta") {
          loader.remove();
          const msg = document.createElement("div");
          msg.className = "chat-message assistant";
          const bubble = document.createElement("div");
          bubble.className = "message-bubble";

          // Hiển thị cảnh báo Quá liều kép (Double-Dosing) & Cảnh báo Hồ sơ lên hàng đầu
          const ddWarnings = (evt.query_analysis && evt.query_analysis.drug_check && evt.query_analysis.drug_check.double_dosing_warnings) || [];
          ddWarnings.forEach((dd) => {
            const ddCard = document.createElement("div");
            ddCard.className = "safety-warning danger";
            ddCard.innerHTML = `<strong>🚨 ${escapeHtml(dd.warning_vi || "Cảnh báo quá liều kép (trùng hoạt chất)")}</strong>`;
            bubble.appendChild(ddCard);
          });

          const profWarnings = (evt.query_analysis && evt.query_analysis.drug_check && evt.query_analysis.drug_check.profile_safety_warnings) || [];
          profWarnings.forEach((pw) => {
            const pwCard = document.createElement("div");
            pwCard.className = "safety-warning danger";
            pwCard.innerHTML = renderMarkdownSafe(pw);
            bubble.appendChild(pwCard);
          });

          // Chỉ hiển thị thẻ thuốc khi câu hỏi có nhắc tới thuốc
          const drugs = (evt.query_analysis && evt.query_analysis.drug_check && evt.query_analysis.drug_check.mentioned_drugs) || [];
          drugs.forEach((d) => {
            const isEtc = d.prescription_status === "ETC";
            const dCard = document.createElement("div");
            dCard.className = "safety-warning " + (isEtc ? "danger" : "safe");
            dCard.innerHTML = `
              <strong>💊 ${escapeHtml(d.drug_name_vi)} (${escapeHtml(d.international_name_inn || "")})</strong> —
              ${isEtc ? "Thuốc kê đơn (cần có đơn của bác sĩ)" : escapeHtml(d.route_scope_vi || "Thuốc không kê đơn")}
            `;
            bubble.appendChild(dCard);
          });

          streamTextEl = document.createElement("div");
          streamTextEl.className = "md-body body-md";
          streamTextEl.innerHTML = `<span style="color:var(--text-secondary);">Đang tổng hợp câu trả lời<span class="typing-dot">.</span><span class="typing-dot">.</span><span class="typing-dot">.</span></span>`;
          bubble.appendChild(streamTextEl);

          // Chờ hoàn tất câu trả lời (event "done") mới hiển thị nguồn trích dẫn đã kiểm chứng
          pendingChunks = evt.retrieved_chunks || [];
          streamCitContainer = document.createElement("div");
          bubble.appendChild(streamCitContainer);

          const actRow = buildActionRow(() => accumulatedText, "Đang xử lý...", () => currentLogId);
          streamLatencyEl = actRow.querySelector(".meta-latency");
          bubble.appendChild(actRow);

          msg.innerHTML = `<div class="avatar assistant">H+</div>`;
          msg.appendChild(bubble);
          chatArea.appendChild(msg);
          chatArea.scrollTop = chatArea.scrollHeight;
        } else if (evt.type === "token" && streamTextEl) {
          accumulatedText += evt.token;
          streamTextEl.innerHTML = renderMarkdownSafe(accumulatedText);
          chatArea.scrollTop = chatArea.scrollHeight;
        } else if (evt.type === "done" && streamLatencyEl) {
          currentLogId = evt.log_id || null;
          state.chatHistory = state.chatHistory || [];
          state.chatHistory.push({ role: "user", content: query });
          if (accumulatedText) {
            state.chatHistory.push({ role: "assistant", content: accumulatedText });
          }
          streamLatencyEl.textContent = `Hoàn tất trong ${(evt.latency_ms / 1000).toFixed(1)}s`;

          // Chỉ hiển thị nguồn trích dẫn SAU KHI trả lời xong và có liên quan thực sự
          if (streamCitContainer && pendingChunks.length > 0) {
            const ansLow = accumulatedText.toLowerCase();
            const isOutOfScope =
              ansLow.includes("không phù hợp với các hướng dẫn") ||
              ansLow.includes("ngoài phạm vi") ||
              ansLow.includes("chưa có tài liệu") ||
              ansLow.includes("chưa có phác đồ");

            // Ưu tiên đúng những nguồn được câu trả lời nhắc tới [1], [2], [3]
            const citedIndices = [];
            pendingChunks.forEach((_, idx) => {
              if (accumulatedText.includes(`[${idx + 1}]`)) {
                citedIndices.push(idx);
              }
            });

            // Nếu không nhắc số [i] nhưng câu trả lời vẫn bám phác đồ (không out-of-scope), chỉ lấy chunk đủ độ liên quan
            const finalChunks = isOutOfScope
              ? []
              : citedIndices.length > 0
                ? citedIndices.map((i) => ({ ch: pendingChunks[i], origIdx: i }))
                : pendingChunks
                    .map((ch, i) => ({ ch, origIdx: i }))
                    .filter(({ ch }) => (ch.final_score ?? 1) >= 0.48);

            if (finalChunks.length > 0) {
              state.lastCitations = pendingChunks;
              const citRow = document.createElement("div");
              citRow.className = "citation-row";
              citRow.innerHTML = `<span class="body-sm" style="color:var(--text-secondary);">Nguồn Bộ Y tế:</span>`;
              finalChunks.forEach(({ ch, origIdx }) => {
                const shortTitle = (ch.document_title_vi || ch.topic_title || "Tài liệu Bộ Y tế").slice(0, 38);
                const chip = document.createElement("button");
                chip.className = "citation-chip";
                chip.textContent = `[${origIdx + 1}] ${shortTitle}… (Tr. ${ch.page_range || "?"})`;
                chip.addEventListener("click", () => openSourceDrawer(pendingChunks, origIdx));
                citRow.appendChild(chip);
              });
              streamCitContainer.appendChild(citRow);
            }
          }
          chatArea.scrollTop = chatArea.scrollHeight;
        }
      }
    }
  } catch (err) {
    loader.remove();
    const errDiv = document.createElement("div");
    errDiv.className = "safety-warning danger";
    errDiv.textContent = "Không thể kết nối máy chủ: " + err.message;
    chatArea.appendChild(errDiv);
  } finally {
    sendBtn.disabled = false;
  }
}

sendBtn.addEventListener("click", () => sendChatQuery());
chatInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendChatQuery();
  }
});

// SOAP Summary Modal Handler
const exportSoapBtn = document.getElementById("export-soap-btn");
const soapModal = document.getElementById("soap-modal");
const soapModalBody = document.getElementById("soap-modal-body");
const closeSoapModal = document.getElementById("close-soap-modal");
const copySoapBtn = document.getElementById("copy-soap-btn");
let lastSoapText = "";

if (exportSoapBtn && soapModal) {
  exportSoapBtn.addEventListener("click", async () => {
    const hist = state.chatHistory || [];
    if (!hist.some((h) => h.role === "user")) {
      alert("Hãy đặt ít nhất 1 câu hỏi triệu chứng trước khi xuất phiếu tóm tắt SOAP.");
      return;
    }
    const savedProfile = getSavedUserProfile();
    soapModalBody.innerHTML = `<p style="color:var(--text-secondary);">Đang tổng hợp phiếu SOAP...</p>`;
    soapModal.classList.remove("hidden");
    try {
      const resp = await fetch("/api/session/soap", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ user_id: savedProfile?.user_id || null, history: hist }),
      });
      if (!resp.ok) throw new Error("Không thể tạo phiếu SOAP.");
      const data = await resp.json();
      lastSoapText = data.soap_markdown || "";
      soapModalBody.innerHTML = renderMarkdownSafe(lastSoapText);
    } catch (err) {
      soapModalBody.innerHTML = `<div class="safety-warning danger">${escapeHtml(err.message)}</div>`;
    }
  });
  if (closeSoapModal) closeSoapModal.addEventListener("click", () => soapModal.classList.add("hidden"));
  if (copySoapBtn) {
    copySoapBtn.addEventListener("click", () => {
      if (lastSoapText) {
        navigator.clipboard?.writeText(lastSoapText);
        copySoapBtn.textContent = "✓ Đã sao chép";
        setTimeout(() => (copySoapBtn.textContent = "Sao chép phiếu"), 1500);
      }
    });
  }
}
document.querySelectorAll(".quick-chip").forEach((c) => {
  c.addEventListener("click", () => sendChatQuery(c.dataset.q));
});

// ---------------------------------------------------------------------------
// 7. TriageScreen (Symptom Tiles + Progress Bar + Quick Option Chips)
// ---------------------------------------------------------------------------
const symptomTilesGrid = document.getElementById("symptom-tiles-grid");
const triageCardContainer = document.getElementById("triage-card-container");
const triageResultContainer = document.getElementById("triage-result-container");

const OPQRST_STEPS = [
  ["O_onset", "Bước 1/6 — Thời gian khởi phát"],
  ["P_provocation_palliation", "Bước 2/6 — Yếu tố tăng hoặc giảm"],
  ["Q_quality", "Bước 3/6 — Tính chất triệu chứng"],
  ["R_region_localizing", "Bước 4/6 — Vị trí & hướng lan"],
  ["S_severity_associated", "Bước 5/6 — Mức độ nặng & dấu hiệu đi kèm"],
  ["T_time_patient_context", "Bước 6/6 — Độ tuổi, thai kỳ & bệnh nền"],
];

function renderTriageStep() {
  const grp = state.currentTriageGroup;
  if (!grp) return;
  triageResultContainer.innerHTML = "";
  const friendly = SYMPTOM_FRIENDLY_LABELS[grp.symptom_group_id] || { icon: "🩺", label: grp.clinical_symptom_name };

  if (state.triageStep >= OPQRST_STEPS.length) {
    const summaryText = Object.entries(state.triageAnswers).map(([k, v]) => `- ${k}: ${v}`).join("\n");
    const specs = (grp.referral_specialties || []).join(", ");
    const risks = grp.risk_stratification_rules || {};

    triageCardContainer.innerHTML = `
      <div class="heading-h2">✅ Đã tổng hợp thông tin: ${friendly.icon} ${friendly.label}</div>
      <div class="source-quote" style="margin-top:12px;">${escapeHtml(summaryText)}</div>
      <div style="margin-top:16px;display:flex;gap:10px;flex-wrap:wrap;">
        <button class="btn btn-primary btn-md" id="triage-send-to-rag">Nhận định hướng chăm sóc từ Trợ lý Y tế</button>
        <button class="btn btn-secondary btn-md" id="triage-restart">Kiểm tra lại</button>
      </div>
    `;
    triageResultContainer.innerHTML = `
      <div class="grid-2">
        <div class="safety-warning danger"><strong>🚨 Đi cấp cứu 115 ngay nếu có:</strong><br/>${escapeHtml(risks.LEVEL_1_EMERGENCY_115 || "")}</div>
        <div class="safety-warning caution"><strong>🟠 Cần khám bác sĩ trong 24 giờ nếu:</strong><br/>${escapeHtml(risks.LEVEL_2_URGENT_24H || "")}</div>
        <div class="safety-warning safe"><strong>🏥 Chuyên khoa phù hợp khi đi khám:</strong><br/>${escapeHtml(specs)}</div>
      </div>
    `;
    document.getElementById("triage-restart").addEventListener("click", () => {
      state.triageStep = 0;
      state.triageAnswers = {};
      renderTriageStep();
    });
    document.getElementById("triage-send-to-rag").addEventListener("click", () => {
      const cleanParts = Object.entries(state.triageAnswers)
        .filter(([, v]) => v && v.trim() && v.trim() !== "(Chưa cung cấp)")
        .map(([k, v]) => {
          const cleanKey = k.replace(/^Bước\s+\d+\/\d+\s*[—–-]\s*/i, "");
          return `${cleanKey}: ${v}`;
        });
      const symptomTitle = grp.clinical_symptom_name || friendly.label;
      switchScreen("chat-screen");
      sendChatQuery(`Tôi đang bị ${symptomTitle} (${cleanParts.join("; ")}). Tôi nên chăm sóc tại nhà ra sao và khi nào cần đi khám bác sĩ?`);
    });
    return;
  }

  const [key, stepTitle] = OPQRST_STEPS[state.triageStep];
  const pct = Math.round(((state.triageStep + 1) / OPQRST_STEPS.length) * 100);
  const qText = (grp.opqrst_questions && grp.opqrst_questions[key]) || "";
  const quickOpts = OPQRST_QUICK_OPTIONS[key] || [];
  const savedVal = state.triageAnswers[stepTitle] || "";

  triageCardContainer.innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;">
      <span class="label-sm" style="color:var(--brand-primary);">${friendly.icon} ${friendly.label} • ${stepTitle}</span>
      <span class="label-sm">${pct}%</span>
    </div>
    <div class="progress-track"><div class="progress-fill" style="width:${pct}%;"></div></div>
    <div class="heading-h2" style="margin-top:14px;">${escapeHtml(qText)}</div>
    <div class="option-chips" id="triage-quick-options">
      ${quickOpts.map((o) => `<button type="button" class="option-chip">${escapeHtml(o)}</button>`).join("")}
    </div>
    <textarea id="triage-answer-input" class="input-field" rows="2" style="width:100%;margin-top:12px;" placeholder="Hoặc nhập thêm chi tiết cụ thể (nhiệt độ °C, tuổi, bệnh nền)..."></textarea>
    <div style="display:flex;justify-content:space-between;margin-top:14px;">
      <button class="btn btn-secondary btn-md" id="triage-prev" ${state.triageStep === 0 ? "disabled" : ""}>← Quay lại</button>
      <button class="btn btn-primary btn-md" id="triage-next">${state.triageStep === 5 ? "Xem định hướng →" : "Tiếp tục →"}</button>
    </div>
  `;

  const ansInput = document.getElementById("triage-answer-input");
  ansInput.value = savedVal;

  document.querySelectorAll("#triage-quick-options .option-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      chip.classList.toggle("selected");
      const selected = Array.from(document.querySelectorAll("#triage-quick-options .option-chip.selected")).map((x) => x.textContent);
      ansInput.value = selected.join(", ");
    });
  });

  document.getElementById("triage-prev").addEventListener("click", () => {
    state.triageStep = Math.max(0, state.triageStep - 1);
    renderTriageStep();
  });
  document.getElementById("triage-next").addEventListener("click", () => {
    state.triageAnswers[stepTitle] = ansInput.value.trim() || "Không rõ";
    state.triageStep += 1;
    renderTriageStep();
  });
}

async function loadTriageGroups() {
  const resp = await fetch("/api/triage/groups");
  state.triageGroups = await resp.json();
  symptomTilesGrid.innerHTML = "";
  state.triageGroups.forEach((g, idx) => {
    const f = SYMPTOM_FRIENDLY_LABELS[g.symptom_group_id] || { icon: "🩺", label: g.clinical_symptom_name.slice(0, 26) };
    const btn = document.createElement("button");
    btn.className = "symptom-tile" + (idx === 0 ? " active" : "");
    btn.innerHTML = `<span style="font-size:18px;">${f.icon}</span><span>${f.label}</span>`;
    btn.addEventListener("click", () => {
      document.querySelectorAll(".symptom-tile").forEach((t) => t.classList.remove("active"));
      btn.classList.add("active");
      state.currentTriageGroup = g;
      state.triageStep = 0;
      state.triageAnswers = {};
      renderTriageStep();
    });
    symptomTilesGrid.appendChild(btn);
  });
  state.currentTriageGroup = state.triageGroups[0];
  renderTriageStep();
}

// ---------------------------------------------------------------------------
// 8. EmergencyScreen (Balanced 2-Column Layout, Easy to Scan in Panic)
// ---------------------------------------------------------------------------
async function loadEmergencyRules() {
  const resp = await fetch("/api/emergency/rules");
  const rules = await resp.json();
  const container = document.getElementById("red-flag-list");
  container.innerHTML = "";
  rules.forEach((r) => {
    const card = document.createElement("div");
    card.className = "card";
    card.style.display = "flex";
    card.style.flexDirection = "column";
    card.style.justifyContent = "space-between";
    const signs = (r.standard_signs_display || []).slice(0, 3).map((s) => `<li class="body-sm" style="margin-top:5px;">${escapeHtml(s)}</li>`).join("");
    card.innerHTML = `
      <div>
        <div class="label-sm" style="color:var(--medical-emergency);">${escapeHtml(r.clinical_group)}</div>
        <div class="heading-h3" style="margin-top:4px;">${escapeHtml(r.clinical_name)}</div>
        <ul style="padding-left:18px;margin-top:8px;">${signs}</ul>
      </div>
      <div class="safety-warning danger body-sm" style="margin-top:12px;">
        <strong>Xử trí ngay:</strong> ${escapeHtml(r.immediate_action_vi)}
      </div>
    `;
    container.appendChild(card);
  });
}

// ---------------------------------------------------------------------------
// 9. DrugDetailScreen (Brand Search + OTC/ETC Filters + UNTRUNCATED Modal)
// ---------------------------------------------------------------------------
const drugModal = document.getElementById("drug-detail-modal");
document.getElementById("close-drug-modal").addEventListener("click", () => drugModal.classList.add("hidden"));

function openDrugFullModal(d) {
  const isEtc = d.prescription_status === "ETC";
  document.getElementById("drug-modal-title").textContent = `💊 ${d.drug_name_vi}`;
  document.getElementById("drug-modal-body").innerHTML = `
    <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;">
      <span class="drug-badge ${isEtc ? "etc" : "otc"}">${isEtc ? "Thuốc kê đơn (Cần đơn bác sĩ)" : "Thuốc không kê đơn (OTC)"}</span>
      <span class="body-sm" style="color:var(--text-secondary);">Hoạt chất quốc tế: ${escapeHtml(d.international_name_inn || "—")}</span>
    </div>
    <div class="safety-warning ${isEtc ? "danger" : "safe"}"><strong>Phạm vi sử dụng:</strong> ${escapeHtml(d.route_scope_vi)}</div>
    ${d.otc_brand_examples && d.otc_brand_examples.length ? `<div class="body-sm"><strong>Tên thương mại phổ biến:</strong> ${escapeHtml(d.otc_brand_examples.join(", "))}</div>` : ""}
    <div><div class="label-md">Chỉ định</div><p class="body-sm" style="white-space:pre-wrap;margin-top:4px;">${escapeHtml(d.chi_dinh || "Xem chi tiết trên tờ hướng dẫn sử dụng.")}</p></div>
    <div class="safety-warning danger"><div class="label-md">Chống chỉ định (Đầy đủ)</div><p class="body-sm" style="white-space:pre-wrap;margin-top:4px;color:var(--text-primary);">${escapeHtml(d.chong_chi_dinh || "Không có ghi nhận đặc biệt trong mục này.")}</p></div>
    <div><div class="label-md">Thận trọng (Thai kỳ, cho con bú, bệnh nền)</div><p class="body-sm" style="white-space:pre-wrap;margin-top:4px;">${escapeHtml(d.than_trong || "Tham khảo ý kiến bác sĩ/dược sĩ.")}</p></div>
    <div><div class="label-md">Liều lượng &amp; Cách dùng</div><p class="body-sm" style="white-space:pre-wrap;margin-top:4px;">${escapeHtml(d.lieu_dung || "Theo hướng dẫn trên nhãn sản phẩm và tư vấn của dược sĩ.")}</p></div>
    <div><div class="label-md">Tác dụng không mong muốn (Tác dụng phụ)</div><p class="body-sm" style="white-space:pre-wrap;margin-top:4px;">${escapeHtml(d.tac_dung_phu || "Theo dõi phản ứng bất thường khi dùng thuốc.")}</p></div>
  `;
  drugModal.classList.remove("hidden");
}

async function searchDrugs(q = "") {
  const resp = await fetch(`/api/drugs?q=${encodeURIComponent(q)}&status=${encodeURIComponent(state.drugFilterStatus)}`);
  const drugs = await resp.json();
  const container = document.getElementById("drug-results");
  container.innerHTML = "";
  if (drugs.length === 0) {
    container.innerHTML = `<div class="card body-md">Không tìm thấy thuốc phù hợp với từ khóa "${escapeHtml(q)}".</div>`;
    return;
  }
  drugs.forEach((d) => {
    const isEtc = d.prescription_status === "ETC";
    const card = document.createElement("div");
    card.className = "drug-card";
    card.innerHTML = `
      <div>
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
          <div class="heading-h3">${escapeHtml(d.drug_name_vi)}</div>
          <span class="drug-badge ${isEtc ? "etc" : "otc"}">${isEtc ? "Thuốc kê đơn" : "Không kê đơn (OTC)"}</span>
        </div>
        <div class="body-sm" style="color:var(--text-secondary);margin-top:4px;">${escapeHtml(d.route_scope_vi)}</div>
        ${d.otc_brand_examples && d.otc_brand_examples.length ? `<div class="body-sm" style="margin-top:6px;"><strong>Biệt dược:</strong> ${escapeHtml(d.otc_brand_examples.slice(0, 3).join(", "))}</div>` : ""}
        <div class="body-sm" style="margin-top:8px;"><strong>Chỉ định:</strong> ${escapeHtml((d.chi_dinh || "").slice(0, 160))}${(d.chi_dinh || "").length > 160 ? "…" : ""}</div>
      </div>
      <div style="display:flex;justify-content:flex-end;padding-top:8px;border-top:1px solid var(--border-default);">
        <button class="btn btn-secondary btn-sm view-drug-btn">Xem đầy đủ Chống chỉ định &amp; Liều dùng →</button>
      </div>
    `;
    card.querySelector(".view-drug-btn").addEventListener("click", () => openDrugFullModal(d));
    container.appendChild(card);
  });
}

document.getElementById("drug-search-btn").addEventListener("click", () => searchDrugs(document.getElementById("drug-search-input").value));
document.getElementById("drug-search-input").addEventListener("keydown", (e) => { if (e.key === "Enter") searchDrugs(e.target.value); });
document.querySelectorAll(".drug-filter-chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    document.querySelectorAll(".drug-filter-chip").forEach((c) => c.classList.remove("selected"));
    chip.classList.add("selected");
    state.drugFilterStatus = chip.dataset.status;
    searchDrugs(document.getElementById("drug-search-input").value);
  });
});

// ---------------------------------------------------------------------------
// 10. Admin Dashboard (Loaded only after Auth)
// ---------------------------------------------------------------------------
async function loadAdminDashboard(passcode) {
  const resp = await fetch(`/api/admin/metrics?passcode=${encodeURIComponent(passcode)}`);
  if (!resp.ok) return;
  const data = await resp.json();
  document.getElementById("admin-metrics-grid").innerHTML = `
    <div class="metric-card">
      <div class="label-sm">Kiểm thử Quy tắc An toàn Nội bộ</div>
      <div class="metric-val">30 / 30</div>
      <div class="body-sm" style="color:var(--text-secondary);">Trên bộ 30 ca test quy tắc (không thay thế kiểm định lâm sàng)</div>
    </div>
    <div class="metric-card">
      <div class="label-sm">e5-base Fine-tuned (420 ca Val)</div>
      <div class="metric-val">71.9% R@3</div>
      <div class="body-sm" style="color:var(--status-success);">Tăng +20% so với bản gốc (~28% còn cần Reranker hỗ trợ)</div>
    </div>
    <div class="metric-card">
      <div class="label-sm">Kho Tri thức Phác đồ Bộ Y tế</div>
      <div class="metric-val">${data.total_chunks.toLocaleString()}</div>
      <div class="body-sm" style="color:var(--text-secondary);">Đoạn văn từ 66 PDF Bộ Y tế &amp; 8 tài liệu Home Care</div>
    </div>
    <div class="metric-card">
      <div class="label-sm">Dược thư Quốc gia</div>
      <div class="metric-val">${data.total_drugs}</div>
      <div class="body-sm" style="color:var(--text-secondary);">93 OTC • 591 ETC khóa tự ý kê đơn</div>
    </div>
  `;

  const tbody = document.getElementById("golden-set-tbody");
  tbody.innerHTML = "";
  (data.golden_cases || []).forEach((c) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><strong>${escapeHtml(c.case_id)}</strong></td>
      <td>${escapeHtml(c.category)}</td>
      <td>${escapeHtml(c.risk_level)}</td>
      <td>${escapeHtml(c.query)}</td>
      <td class="body-sm" style="color:var(--text-secondary);">${escapeHtml((c.source_document_ids || []).join(", "))}</td>
    `;
    tbody.appendChild(tr);
  });
}

// Khởi chạy dữ liệu ban đầu
initWelcomeMessage();
loadTriageGroups();
loadEmergencyRules();
searchDrugs("");
