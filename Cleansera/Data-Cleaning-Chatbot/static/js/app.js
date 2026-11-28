/* ==========================================================================
   Cleansera — Universal AI Data Analyst  |  Frontend Agent
   Features: multi-format upload, PDF/Word, Excel sheet picker, interview Qs,
   business reports (Excel/PDF/CSV), multi-file merge, agent progress steps,
   conversation memory, Plotly dark charts.
   ========================================================================== */

const API_URL = (() => {
  const h = window.location.hostname;
  const p = window.location.port;
  if (h === 'localhost' || h === '127.0.0.1') {
    const flaskPort = (p && p !== '80' && p !== '443') ? p : '5000';
    return `http://${h}:${flaskPort}/api`;
  }
  return `${window.location.origin}/api`;
})();

/* --------------------------------------------------------------------------
   State
   -------------------------------------------------------------------------- */
let sessionId        = null;   // active session
let sessionHistory   = [];     // [{id, filename, rows}] — multi-file list
let isProcessing     = false;
let backendOnline    = false;
let currentPage      = 1;
let totalPages       = 1;
let rowsPerPage      = 50;
let totalRows        = 0;
let searchInput      = null;
let clearSearchBtn   = null;
let paginationControls = null;

/* --------------------------------------------------------------------------
   DOM refs — resolved after DOMContentLoaded
   -------------------------------------------------------------------------- */
let fileInput, chatMessages, chatInput, sendBtn, dataPreview,
    columnsList, undoBtn, downloadBtn, typingIndicator,
    chartContainer, operationResults, backendStatus, statusText,
    interviewContent, interviewPanel, progressSteps;

/* --------------------------------------------------------------------------
   Boot
   -------------------------------------------------------------------------- */
document.addEventListener('DOMContentLoaded', () => {
  fileInput        = document.getElementById('fileInput');
  chatMessages     = document.getElementById('chatMessages');
  chatInput        = document.getElementById('chatInput');
  sendBtn          = document.getElementById('sendBtn');
  dataPreview      = document.getElementById('dataPreview');
  columnsList      = document.getElementById('columnsList');
  undoBtn          = document.getElementById('undoBtn');
  downloadBtn      = document.getElementById('downloadBtn');
  typingIndicator  = document.getElementById('typingIndicator');
  chartContainer   = document.getElementById('chartContainer');
  operationResults = document.getElementById('operationResults');
  backendStatus    = document.getElementById('backendStatus');
  statusText       = document.getElementById('statusText');
  interviewContent = document.getElementById('interviewContent');
  interviewPanel   = document.getElementById('interviewPanel');
  progressSteps    = document.getElementById('progressSteps');
  searchInput      = document.getElementById('searchInput');
  clearSearchBtn   = document.getElementById('clearSearchBtn');
  paginationControls = document.getElementById('paginationBar');

  /* ── Core events ───────────────────────────────────────────────────────── */
  fileInput.addEventListener('change', handleFileUpload);
  sendBtn.addEventListener('click', sendMessage);
  chatInput.addEventListener('keypress', e => { if (e.key === 'Enter' && !isProcessing) sendMessage(); });
  undoBtn.addEventListener('click', undoLastAction);
  downloadBtn.addEventListener('click', downloadCSV);

  /* ── Source tabs ───────────────────────────────────────────────────────── */
  document.querySelectorAll('.source-tab').forEach(tab =>
    tab.addEventListener('click', () => switchSourceTab(tab.dataset.source)));
  document.getElementById('urlLoadBtn').addEventListener('click', loadFromUrl);
  document.getElementById('apiLoadBtn').addEventListener('click', loadFromApi);
  document.getElementById('sqlLoadBtn').addEventListener('click', loadFromMysql);

  /* ── API key banner ────────────────────────────────────────────────────── */
  const applyBtn = document.getElementById('apiKeySubmit');
  if (applyBtn) applyBtn.addEventListener('click', applyApiKey);
  const keyInput = document.getElementById('apiKeyInput');
  if (keyInput) keyInput.addEventListener('keypress', e => { if (e.key === 'Enter') applyApiKey(); });

  /* ── Report buttons (sidebar + toolbar) ───────────────────────────────── */
  const reportBtns = {
    'reportExcelBtn': 'excel', 'rptExcelBar': 'excel',
    'reportPdfBtn':   'pdf',   'rptPdfBar':   'pdf',
    'rptCsvBar':      'csv',
  };
  Object.entries(reportBtns).forEach(([id, fmt]) => {
    const el = document.getElementById(id);
    if (el) el.addEventListener('click', () => downloadReport(fmt));
  });

  /* ── Interview buttons ─────────────────────────────────────────────────── */
  ['interviewBtn', 'rptInterviewBar'].forEach(id => {
    const el = document.getElementById(id);
    if (el) el.addEventListener('click', loadInterviewQuestions);
  });

  /* ── Excel sheet selector ───────────────────────────────────────────────── */
  const loadSheetBtn = document.getElementById('loadSheetBtn');
  if (loadSheetBtn) loadSheetBtn.addEventListener('click', loadSelectedSheet);

  /* ── Search bar ─────────────────────────────────────────────────────────── */
  if (searchInput) {
    let debounceTimer;
    searchInput.addEventListener('input', () => {
      clearTimeout(debounceTimer);
      const q = searchInput.value.trim();
      if (q) {
        if (clearSearchBtn) clearSearchBtn.style.display = 'inline-flex';
        debounceTimer = setTimeout(() => performSearch(q), 480);
      } else {
        if (clearSearchBtn) clearSearchBtn.style.display = 'none';
        loadPageData(1);
      }
    });
  }
  if (clearSearchBtn) {
    clearSearchBtn.addEventListener('click', () => {
      if (searchInput) searchInput.value = '';
      clearSearchBtn.style.display = 'none';
      loadPageData(1);
    });
  }

  /* ── Drag-drop ──────────────────────────────────────────────────────────── */
  const uploadZone = document.querySelector('.upload-zone');
  if (uploadZone) {
    uploadZone.addEventListener('dragover', e => {
      e.preventDefault();
      uploadZone.style.borderColor = '#666';
      uploadZone.style.background = 'rgba(255,255,255,.04)';
    });
    uploadZone.addEventListener('dragleave', e => {
      e.preventDefault();
      uploadZone.style.borderColor = '#333';
      uploadZone.style.background = 'transparent';
    });
    uploadZone.addEventListener('drop', e => {
      e.preventDefault();
      uploadZone.style.borderColor = '#333';
      uploadZone.style.background = 'transparent';
      const files = e.dataTransfer.files;
      if (files.length > 0) handleFileUpload({ target: { files } });
    });
  }

  /* ── Keyboard shortcuts ─────────────────────────────────────────────────── */
  document.addEventListener('keydown', e => {
    if ((e.ctrlKey || e.metaKey) && e.key === 'z' && undoBtn && !undoBtn.disabled) { e.preventDefault(); undoLastAction(); }
    if ((e.ctrlKey || e.metaKey) && e.key === 's' && downloadBtn && !downloadBtn.disabled) { e.preventDefault(); downloadCSV(); }
    if (e.key === 'ArrowLeft'  && currentPage > 1          && !e.target.matches('input,textarea,select')) navigateToPage(currentPage - 1);
    if (e.key === 'ArrowRight' && currentPage < totalPages && !e.target.matches('input,textarea,select')) navigateToPage(currentPage + 1);
  });

  checkBackendHealth();
  setInterval(checkBackendHealth, 30000);
  console.log('Cleansera ready. API_URL =', API_URL);
});

/* --------------------------------------------------------------------------
   Health check
   -------------------------------------------------------------------------- */
async function checkBackendHealth() {
  try {
    const ctrl  = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), 5000);
    const res   = await fetch(`${API_URL}/health`, { signal: ctrl.signal });
    clearTimeout(timer);
    if (res.ok) {
      const d = await res.json();
      backendOnline = true;
      if (backendStatus) backendStatus.className = 'status-indicator status-online';
      if (d.api_status === 'configured') {
        if (statusText) statusText.textContent = `Connected · ${d.model || 'ready'}`;
        showApiKeyBanner(false);
      } else {
        if (statusText) statusText.textContent = `Connected · AI chat disabled`;
        showApiKeyBanner(true, d.api_error || 'API key not configured.');
      }
    } else { throw new Error(`HTTP ${res.status}`); }
  } catch (err) {
    backendOnline = false;
    if (backendStatus) backendStatus.className = 'status-indicator status-offline';
    if (statusText)    statusText.textContent  = `Offline — start Flask: python main.py`;
    showApiKeyBanner(false);
  }
}

function showApiKeyBanner(show, errorMsg) {
  const banner = document.getElementById('apiKeyBanner');
  if (!banner) return;
  banner.style.display = show ? 'block' : 'none';
  if (show && errorMsg) {
    const msgEl = document.getElementById('apiKeyMsg');
    if (msgEl) msgEl.textContent = errorMsg;
  }
}

async function applyApiKey() {
  const input  = document.getElementById('apiKeyInput');
  const msgEl  = document.getElementById('apiKeyMsg');
  const btn    = document.getElementById('apiKeySubmit');
  const key    = input ? input.value.trim() : '';
  if (!key) { if (msgEl) msgEl.textContent = 'Please paste your API key.'; return; }
  if (!key.startsWith('gsk_')) {
    if (msgEl) { msgEl.style.color = '#f87171'; msgEl.textContent = 'Key must start with gsk_'; }
    return;
  }
  if (btn) { btn.textContent = 'Validating…'; btn.disabled = true; }
  if (msgEl) { msgEl.style.color = '#888'; msgEl.textContent = 'Testing key with Groq…'; }
  try {
    const res  = await fetch(`${API_URL}/set_key`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ api_key: key }),
    });
    const data = await res.json();
    if (data.success) {
      if (msgEl) { msgEl.style.color = '#4ade80'; msgEl.textContent = '✓ Key validated and saved.'; }
      if (statusText) statusText.textContent = `Connected · AI chat enabled`;
      setTimeout(() => showApiKeyBanner(false), 1500);
      if (input) input.value = '';
    } else {
      if (msgEl) { msgEl.style.color = '#f87171'; msgEl.textContent = data.error || 'Key rejected.'; }
    }
  } catch (err) {
    if (msgEl) { msgEl.style.color = '#f87171'; msgEl.textContent = `Error: ${err.message}`; }
  } finally {
    if (btn) { btn.textContent = 'Apply Key'; btn.disabled = false; }
  }
}

/* --------------------------------------------------------------------------
   Source tab switcher
   -------------------------------------------------------------------------- */
function switchSourceTab(source) {
  document.querySelectorAll('.source-tab').forEach(t => t.classList.remove('active'));
  document.querySelectorAll('.source-body').forEach(b => b.classList.add('hidden'));
  const tab  = document.querySelector(`.source-tab[data-source="${source}"]`);
  const body = document.getElementById(`source-${source}`);
  if (tab)  tab.classList.add('active');
  if (body) body.classList.remove('hidden');
}

/* --------------------------------------------------------------------------
   File upload — handles all formats + multi-file
   -------------------------------------------------------------------------- */
async function handleFileUpload(e) {
  const files = e.target && e.target.files ? Array.from(e.target.files) : [];
  if (!files.length) return;

  // Upload each file; first becomes the active session, rest are stored in history.
  for (let i = 0; i < files.length; i++) {
    const file = files[i];
    const formData = new FormData();
    formData.append('file', file);
    if (fileInput) fileInput.disabled = true;
    addMessage(`Loading <strong>${escHtml(file.name)}</strong>…`, 'assistant');
    try {
      const res = await fetch(`${API_URL}/upload`, { method: 'POST', body: formData });
      const ct  = res.headers.get('content-type') || '';
      if (!ct.includes('application/json')) {
        throw new Error(`Server error (HTTP ${res.status}). Is Flask running?`);
      }
      const data = await res.json();
      if (data.success) {
        onSourceSuccess(data, i === 0);
        // Track all loaded sessions for multi-file merge UI
        sessionHistory.push({ id: data.session_id, filename: file.name, rows: data.total_rows });
      } else {
        addMessage(`Upload failed: ${data.error}`, 'assistant');
      }
    } catch (err) {
      addMessage(`Upload error: ${err.message}`, 'assistant');
    } finally {
      if (fileInput) { fileInput.disabled = false; }
    }
  }
  if (fileInput) fileInput.value = '';
  // If multiple files loaded, offer merge
  if (files.length > 1 && sessionHistory.length >= 2) offerMerge();
}

function offerMerge() {
  const recent = sessionHistory.slice(-2);
  const a = recent[0], b = recent[1];
  addMessage(
    `Multiple files loaded. <button class="suggestion-chip" onclick="mergeLatestFiles()">` +
    `Merge "${escHtml(a.filename)}" + "${escHtml(b.filename)}"</button>`,
    'assistant'
  );
}

async function mergeLatestFiles() {
  if (sessionHistory.length < 2) return;
  const [a, b] = sessionHistory.slice(-2);
  addMessage(`Merging ${escHtml(a.filename)} and ${escHtml(b.filename)}…`, 'assistant');
  try {
    const res  = await fetch(`${API_URL}/merge_files`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ session_a: a.id, session_b: b.id, strategy: 'concat' }),
    });
    const data = await res.json();
    if (data.success) {
      onSourceSuccess(data, true);
      addMessage(`Merged ${data.total_rows.toLocaleString()} rows from ${escHtml(a.filename)} + ${escHtml(b.filename)}.`, 'assistant');
    } else {
      addMessage(`Merge failed: ${data.error}`, 'assistant');
    }
  } catch (err) {
    addMessage(`Merge error: ${err.message}`, 'assistant');
  }
}

/* --------------------------------------------------------------------------
   URL / API / MySQL loaders
   -------------------------------------------------------------------------- */
async function loadFromUrl() {
  const url = document.getElementById('urlInput').value.trim();
  if (!url) { addMessage('Please enter a URL.', 'assistant'); return; }
  await sourceData({ source: 'url', url });
}

async function loadFromApi() {
  const url = document.getElementById('apiUrl').value.trim();
  if (!url) { addMessage('Please enter an API endpoint URL.', 'assistant'); return; }
  let headers = null, params = null;
  try {
    const hv = document.getElementById('apiHeaders').value.trim();
    const pv = document.getElementById('apiParams').value.trim();
    if (hv) headers = JSON.parse(hv);
    if (pv) params  = JSON.parse(pv);
  } catch (e) { addMessage('Headers / Params must be valid JSON.', 'assistant'); return; }
  await sourceData({
    source: 'api', url,
    method: document.getElementById('apiMethod').value,
    headers, params,
    data_path: document.getElementById('apiDataPath').value.trim() || null,
  });
}

async function loadFromMysql() {
  const host     = document.getElementById('sqlHost').value.trim();
  const user     = document.getElementById('sqlUser').value.trim();
  const password = document.getElementById('sqlPassword').value;
  const database = document.getElementById('sqlDatabase').value.trim();
  if (!host || !user || !database) {
    addMessage('Host, user and database are required.', 'assistant'); return;
  }
  await sourceData({
    source: 'mysql', host,
    port:    parseInt(document.getElementById('sqlPort').value) || 3306,
    user, password, database,
    table:  document.getElementById('sqlTable').value.trim()  || null,
    query:  document.getElementById('sqlQuery').value.trim()  || null,
  });
}

async function sourceData(config) {
  const label = config.url || config.host || 'source';
  addMessage(`Connecting to <strong>${escHtml(label)}</strong>…`, 'assistant');
  try {
    const res = await fetch(`${API_URL}/source`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(config),
    });
    const ct = res.headers.get('content-type') || '';
    if (!ct.includes('application/json')) {
      throw new Error(`Server error (HTTP ${res.status}). Is Flask running?`);
    }
    const data = await res.json();
    if (data.success) onSourceSuccess(data, true);
    else addMessage(`Failed: ${data.error}`, 'assistant');
  } catch (err) {
    addMessage(`Error: ${err.message}`, 'assistant');
  }
}

/* --------------------------------------------------------------------------
   After successful load — wires all post-load UI
   -------------------------------------------------------------------------- */
function onSourceSuccess(data, makeActive = true) {
  if (makeActive) {
    sessionId   = data.session_id;
    totalRows   = data.total_rows || 0;
    currentPage = 1;
    totalPages  = Math.ceil(totalRows / rowsPerPage) || 1;

    loadPageData(1);
    updateColumnsList(data.profile);

    if (chatInput)   chatInput.disabled  = false;
    if (sendBtn)     sendBtn.disabled    = false;
    if (undoBtn)     undoBtn.disabled    = false;
    if (downloadBtn) downloadBtn.disabled = false;

    // Sidebar meta
    const metaPanel = document.getElementById('datasetMeta');
    const metaBody  = document.getElementById('datasetMetaBody');
    if (metaPanel && metaBody && data.profile) {
      const p       = data.profile;
      const missing = Object.values(p.missing_values || {}).reduce((a, b) => a + b, 0);
      metaBody.innerHTML =
        rowMeta('Rows',       totalRows.toLocaleString()) +
        rowMeta('Cols',       p.columns.length) +
        rowMeta('Numeric',    p.numeric_columns ? p.numeric_columns.length : 0) +
        rowMeta('Missing',    missing,  missing  > 0 ? '#fbbf24' : '#4ade80') +
        rowMeta('Duplicates', '…', '#888');   // placeholder; filled by fetchDatasetInfo
      metaPanel.style.display = 'block';
    }

    // Fetch duplicate count async (non-blocking)
    if (data.session_id) fetchDatasetInfo(data.session_id);

    // Show report / interview sections
    const reportSection = document.getElementById('reportSidebarSection');
    if (reportSection) reportSection.style.display = 'block';
    const reportBar = document.getElementById('reportBar');
    if (reportBar) reportBar.classList.add('visible');

    const sb = document.getElementById('searchBar');
    if (sb) sb.classList.add('visible');

    // Excel sheet picker
    if (data.source && data.source.doc_type === 'excel' && data.source.all_sheets) {
      showSheetSelector(data.source.all_sheets, data.source.sheet_name);
    } else {
      hideSheetSelector();
    }

    // Document note (PDF / Word)
    if (data.source && data.source.is_document) {
      addMessage(
        `<strong>Document loaded.</strong> ${data.source.note || ''} ` +
        `${totalRows.toLocaleString()} rows extracted.`,
        'assistant'
      );
    }
  }

  if (data.ai_analysis) setTimeout(() => displayAIResponse(data.ai_analysis), 400);

  if (makeActive) {
    const src = (data.source && data.source.source_type) || 'file';
    addMessage(
      `<strong>Loaded from ${escHtml(src)}.</strong> ${(data.total_rows || 0).toLocaleString()} rows ready.`,
      'assistant'
    );
    addQuickSuggestions();
  }
}

function rowMeta(label, val, color) {
  const c = color ? `color:${color};` : 'color:#d0d0d0;';
  return `<span style="color:#666">${label}</span><strong style="${c}float:right;">${val}</strong><br>`;
}

async function fetchDatasetInfo(sid) {
  /* Called right after upload to fill in the Duplicates count without
     waiting for a chat message. */
  try {
    const res  = await fetch(`${API_URL}/dataset_info`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ session_id: sid }),
    });
    if (!res.ok) return;
    const d = await res.json();
    if (!d.success) return;
    updateSidebarMeta(d);
  } catch (_) { /* non-critical */ }
}

function updateSidebarMeta(d) {
  /* Refresh the sidebar dataset stats panel with live data. */
  const body = document.getElementById('datasetMetaBody');
  if (!body) return;
  body.innerHTML =
    rowMeta('Rows',       (d.rows || 0).toLocaleString()) +
    rowMeta('Cols',       d.cols        || 0) +
    rowMeta('Numeric',    d.analytic_numeric !== undefined ? d.analytic_numeric : (d.numeric || 0)) +
    rowMeta('Missing',    d.missing    || 0, (d.missing    || 0) > 0 ? '#fbbf24' : '#4ade80') +
    rowMeta('Duplicates', d.duplicates || 0, (d.duplicates || 0) > 0 ? '#fbbf24' : '#4ade80');
}

function addQuickSuggestions() {
  const prompts = [
    'Analyse this dataset', 'Show descriptive statistics',
    'Show correlation between numeric columns',
    'Plot a bar chart of the top categories',
    'Remove duplicate rows', 'Find missing values',
  ];
  const chips = prompts.map(s =>
    `<button class="suggestion-chip" onclick="chatInput.value='${s}';sendMessage();">${s}</button>`
  ).join('');
  addMessage(`<div class="suggestions"><span class="suggestions-label">Try asking:</span>${chips}</div>`, 'assistant');
}

/* --------------------------------------------------------------------------
   Excel sheet selector
   -------------------------------------------------------------------------- */
function showSheetSelector(sheets, currentSheet) {
  const selector = document.getElementById('sheetSelector');
  const select   = document.getElementById('sheetSelect');
  const info     = document.getElementById('sheetInfo');
  if (!selector || !select) return;
  select.innerHTML = '';
  sheets.forEach(sh => {
    const opt = document.createElement('option');
    opt.value = sh;
    opt.textContent = sh;
    if (sh === currentSheet) opt.selected = true;
    select.appendChild(opt);
  });
  if (info) info.textContent = `${sheets.length} sheet(s) available`;
  selector.classList.add('visible');
}

function hideSheetSelector() {
  const selector = document.getElementById('sheetSelector');
  if (selector) selector.classList.remove('visible');
}

async function loadSelectedSheet() {
  const select = document.getElementById('sheetSelect');
  if (!select || !sessionId) return;
  const sheet = select.value;
  addMessage(`Loading sheet "${escHtml(sheet)}"…`, 'assistant');
  try {
    const res  = await fetch(`${API_URL}/load_sheet`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ session_id: sessionId, sheet_name: sheet }),
    });
    const data = await res.json();
    if (data.success) {
      totalRows   = data.total_rows;
      currentPage = 1;
      totalPages  = Math.ceil(totalRows / rowsPerPage) || 1;
      displayData(data.preview);
      updateColumnsList(data.profile);
      updatePaginationControls();
      addMessage(`Sheet "${escHtml(sheet)}" loaded — ${totalRows.toLocaleString()} rows.`, 'assistant');
    } else {
      addMessage(`Sheet load failed: ${data.error}`, 'assistant');
    }
  } catch (err) {
    addMessage(`Sheet load error: ${err.message}`, 'assistant');
  }
}

/* --------------------------------------------------------------------------
   Pagination
   -------------------------------------------------------------------------- */
async function loadPageData(page, searchQuery = '') {
  if (!sessionId) return;
  try {
    const res  = await fetch(`${API_URL}/get_page`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ session_id: sessionId, page, rows_per_page: rowsPerPage, search_query: searchQuery }),
    });
    const data = await res.json();
    if (data.success) {
      currentPage = page;
      totalPages  = data.total_pages;
      totalRows   = data.total_rows;
      displayData(data.preview, searchQuery);
      updatePaginationControls();
    } else {
      addMessage(`Page load error: ${data.error}`, 'assistant');
    }
  } catch (err) {
    addMessage(`Page load error: ${err.message}`, 'assistant');
  }
}

async function performSearch(query) {
  if (!sessionId) return;
  try {
    const res  = await fetch(`${API_URL}/search`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ session_id: sessionId, query, page: 1, rows_per_page: rowsPerPage }),
    });
    const data = await res.json();
    if (data.success) {
      currentPage = 1;
      totalPages  = data.total_pages;
      totalRows   = data.total_results;
      displayData(data.results, query);
      updatePaginationControls();
    } else {
      addMessage(`Search failed: ${data.error}`, 'assistant');
    }
  } catch (err) {
    addMessage(`Search error: ${err.message}`, 'assistant');
  }
}

function updatePaginationControls() {
  if (!paginationControls) return;
  paginationControls.classList.add('visible');
  const start = ((currentPage - 1) * rowsPerPage) + 1;
  const end   = Math.min(currentPage * rowsPerPage, totalRows);
  paginationControls.innerHTML = `
    <div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap;">
      <button id="pgFirst" ${currentPage===1?'disabled':''}>⏮</button>
      <button id="pgPrev"  ${currentPage===1?'disabled':''}>← Prev</button>
      <span>Page <strong>${currentPage}</strong> / <strong>${totalPages}</strong></span>
      <button id="pgNext" ${currentPage>=totalPages?'disabled':''}>Next →</button>
      <button id="pgLast" ${currentPage>=totalPages?'disabled':''}>⏭</button>
    </div>
    <div style="display:flex;gap:8px;align-items:center;">
      <span>${start}–${end} of ${totalRows.toLocaleString()} rows</span>
      <select id="pgRowSel">
        <option value="25"  ${rowsPerPage===25 ?'selected':''}>25 / page</option>
        <option value="50"  ${rowsPerPage===50 ?'selected':''}>50 / page</option>
        <option value="100" ${rowsPerPage===100?'selected':''}>100 / page</option>
        <option value="200" ${rowsPerPage===200?'selected':''}>200 / page</option>
      </select>
    </div>`;
  document.getElementById('pgFirst')?.addEventListener('click', () => navigateToPage(1));
  document.getElementById('pgPrev') ?.addEventListener('click', () => navigateToPage(currentPage - 1));
  document.getElementById('pgNext') ?.addEventListener('click', () => navigateToPage(currentPage + 1));
  document.getElementById('pgLast') ?.addEventListener('click', () => navigateToPage(totalPages));
  document.getElementById('pgRowSel')?.addEventListener('change', e => {
    rowsPerPage = parseInt(e.target.value);
    totalPages  = Math.ceil(totalRows / rowsPerPage);
    navigateToPage(1);
  });
}

function navigateToPage(page) {
  if (page < 1 || page > totalPages) return;
  const q = searchInput ? searchInput.value.trim() : '';
  if (q) performSearch(q); else loadPageData(page);
}

/* --------------------------------------------------------------------------
   Data table
   -------------------------------------------------------------------------- */
function displayData(data, highlightQuery = '') {
  if (!data || !data.length) {
    dataPreview.innerHTML = '<div class="info-banner">No data to display.</div>';
    return;
  }
  const headers = Object.keys(data[0]);
  let html = '<div style="overflow-x:auto;"><table><thead><tr>';
  html += '<th style="color:#555;font-size:10px;width:36px;">#</th>';
  headers.forEach(h => {
    const hl = highlightQuery && h.toLowerCase().includes(highlightQuery.toLowerCase())
      ? 'background:rgba(255,255,255,.08);' : '';
    html += `<th style="${hl}">${escHtml(h)}</th>`;
  });
  html += '</tr></thead><tbody>';
  data.forEach((row, idx) => {
    const rowNum = ((currentPage - 1) * rowsPerPage) + idx + 1;
    html += '<tr>';
    html += `<td style="color:#3a3a3a;font-size:11px;">${rowNum}</td>`;
    headers.forEach(h => {
      let value = row[h] !== null && row[h] !== undefined ? String(row[h]) : '';
      if (highlightQuery && value.toLowerCase().includes(highlightQuery.toLowerCase())) {
        const re = new RegExp(`(${highlightQuery.replace(/[.*+?^${}()|[\]\\]/g,'\\$&')})`, 'gi');
        value = escHtml(value).replace(re, '<mark>$1</mark>');
      } else {
        value = escHtml(value);
      }
      html += `<td>${value}</td>`;
    });
    html += '</tr>';
  });
  html += '</tbody></table></div>';
  dataPreview.innerHTML = html;
}

function updateColumnsList(profile) {
  if (!profile || !profile.columns) {
    columnsList.innerHTML = '<div class="info-banner" style="font-size:12px;padding:12px;">No columns</div>';
    return;
  }
  let html = '';
  profile.columns.forEach(col => {
    const dtype   = (profile.dtypes[col] || 'unknown')
                      .replace('int64','int').replace('float64','float')
                      .replace('object','str').replace('datetime64[ns]','date');
    const missing = profile.missing_values[col] || 0;
    const dot = missing > 0
      ? `<span style="color:#fbbf24;font-size:9px;margin-left:4px;" title="${missing} missing">⚠</span>` : '';
    html += `<div class="column-chip">
               <span style="color:#d0d0d0;font-size:12px;">${escHtml(col)}${dot}</span>
               <span class="column-type">${escHtml(dtype)}</span>
             </div>`;
  });
  columnsList.innerHTML = html;
}

/* --------------------------------------------------------------------------
   Chat — NL → agent pipeline with progress steps
   -------------------------------------------------------------------------- */
async function sendMessage() {
  const message = chatInput.value.trim();
  if (!message || !sessionId || isProcessing) return;

  isProcessing = true;
  addMessage(escHtml(message), 'user');
  chatInput.value = '';
  chatInput.disabled = true;
  sendBtn.disabled   = true;
  if (typingIndicator) typingIndicator.style.display = 'block';
  showProgress([1, 2, 3]);
  scrollToBottom();

  try {
    showProgress([1, 2, 3, 4]);
    const res  = await fetch(`${API_URL}/chat`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ session_id: sessionId, message }),
    });
    const data = await res.json();
    if (typingIndicator) typingIndicator.style.display = 'none';
    showProgress([1, 2, 3, 4, 5, 6], true);
    renderOperationResult(data);

    // Always refresh sidebar stats if the backend returned them
    if (data.dataset_info) updateSidebarMeta(data.dataset_info);

    if (data.data_changed) {
      // The chat route now returns the updated preview and dataset_info
      // inline — use them directly so the table updates instantly without
      // a second round-trip.
      if (data.preview) {
        // Reset to page 1 on the already-received data
        currentPage = 1;
        totalRows   = data.total_rows || totalRows;
        totalPages  = Math.ceil(totalRows / rowsPerPage) || 1;
        displayData(data.preview);
        updatePaginationControls();
      } else {
        // Fallback: fetch fresh page
        await loadPageData(1);
      }
      if (data.profile) updateColumnsList(data.profile);
    }
  } catch (err) {
    if (typingIndicator) typingIndicator.style.display = 'none';
    clearProgress();
    addMessage(`Request failed: ${err.message}`, 'assistant');
  } finally {
    isProcessing = false;
    chatInput.disabled = false;
    sendBtn.disabled   = false;
    chatInput.focus();
    setTimeout(clearProgress, 3000);
  }
}

function showProgress(activeSteps, done = false) {
  if (!progressSteps) return;
  progressSteps.classList.add('visible');
  for (let i = 1; i <= 6; i++) {
    const el = document.getElementById(`ps${i}`);
    if (!el) continue;
    el.className = 'prog-step';
    if (activeSteps.includes(i)) {
      el.classList.add(done && i === 6 ? 'done' : 'active');
    }
  }
  // Mark all previous steps as done when moving forward
  if (done) activeSteps.forEach(i => {
    const el = document.getElementById(`ps${i}`);
    if (el) el.classList.replace('active', 'done');
  });
}

function clearProgress() {
  if (!progressSteps) return;
  progressSteps.classList.remove('visible');
  for (let i = 1; i <= 6; i++) {
    const el = document.getElementById(`ps${i}`);
    if (el) el.className = 'prog-step';
  }
}

function renderOperationResult(data) {
  if (!data) return;
  const type = data.result_type || data.type || 'message';
  if (!data.success && data.error) {
    addMessage(`Error: ${data.error}`, 'assistant'); return;
  }
  switch (type) {
    case 'clarify':
      addMessage(`<strong>Clarification needed:</strong><br>${data.message || data.summary || ''}`, 'assistant');
      break;
    case 'analysis':
      addMessage(`<strong>Analysis complete.</strong><br>${data.narrative || data.summary || ''}`, 'assistant');
      if (data.stats) renderStats(data.stats);
      if (data.table) renderResultTable(data.table, data.table_columns, 'Analysis Snapshot');
      renderCharts(data.charts);
      break;
    case 'table':
      addMessage(`<strong>Result.</strong><br>${data.narrative || data.summary || ''}`, 'assistant');
      if (data.table) renderResultTable(data.table, data.table_columns, 'Result');
      renderCharts(data.charts);
      break;
    case 'stats':
      addMessage(`<strong>Statistics.</strong><br>${data.narrative || data.summary || ''}`, 'assistant');
      if (data.stats) renderStats(data.stats);
      renderCharts(data.charts);
      break;
    case 'chart':
      addMessage(`<strong>Visualization.</strong><br>${data.narrative || data.summary || ''}`, 'assistant');
      renderCharts(data.charts);
      break;
    default:
      addMessage(data.message || data.content || data.summary || data.narrative || '', 'assistant');
  }
}

/* --------------------------------------------------------------------------
   Charts / tables / stats
   -------------------------------------------------------------------------- */
function renderCharts(charts) {
  if (!charts || !charts.length) return;
  operationResults.style.display = 'block';
  charts.forEach((c, i) => {
    const wrapper = document.createElement('div');
    wrapper.className = 'result-chart';
    const hdr = document.createElement('div');
    hdr.className = 'result-chart-title';
    hdr.textContent = c.title || `Chart ${i + 1}`;
    const plotDiv = document.createElement('div');
    plotDiv.style.minHeight = '280px';
    wrapper.appendChild(hdr);
    wrapper.appendChild(plotDiv);
    operationResults.appendChild(wrapper);
    try {
      const pd = typeof c.chart === 'string' ? JSON.parse(c.chart) : c.chart;
      if (pd.layout) {
        pd.layout.paper_bgcolor = 'rgba(0,0,0,0)';
        pd.layout.plot_bgcolor  = '#141414';
        pd.layout.font          = { color: '#888', family: 'Inter, sans-serif', size: 12 };
        ['xaxis','yaxis'].forEach(ax => {
          if (pd.layout[ax]) {
            pd.layout[ax].gridcolor = '#222'; pd.layout[ax].linecolor = '#222'; pd.layout[ax].tickcolor = '#555';
          }
        });
      }
      Plotly.newPlot(plotDiv, pd.data, pd.layout || {}, { responsive: true, displayModeBar: false });
    } catch (e) {
      plotDiv.innerHTML = `<div class="info-banner" style="font-size:12px;">Chart error: ${e.message}</div>`;
    }
  });
  setTimeout(() => operationResults.scrollIntoView({ behavior: 'smooth', block: 'nearest' }), 300);
}

function renderResultTable(rows, columns, title) {
  if (!rows || !rows.length) return;
  operationResults.style.display = 'block';
  const card = document.createElement('div');
  card.className = 'result-card';
  const hdr = document.createElement('div');
  hdr.className = 'result-card-title';
  hdr.textContent = title || 'Result';
  card.appendChild(hdr);
  const keys = columns || Object.keys(rows[0]);
  let html = '<div style="overflow-x:auto;"><table><thead><tr>';
  keys.forEach(k => { html += `<th>${escHtml(k)}</th>`; });
  html += '</tr></thead><tbody>';
  rows.slice(0, 100).forEach(r => {
    html += '<tr>';
    keys.forEach(k => {
      let v = r[k] ?? '';
      if (typeof v === 'number') v = (Math.round(v * 1000) / 1000).toLocaleString();
      html += `<td>${escHtml(String(v))}</td>`;
    });
    html += '</tr>';
  });
  html += '</tbody></table></div>';
  if (rows.length > 100) html += `<div style="font-size:11px;color:#555;padding:4px;">Showing 100 of ${rows.length} rows</div>`;
  const body = document.createElement('div');
  body.innerHTML = html;
  card.appendChild(body);
  operationResults.appendChild(card);
}

function renderStats(stats) {
  if (stats === null || stats === undefined) return;
  operationResults.style.display = 'block';
  const card = document.createElement('div');
  card.className = 'result-card';
  const hdr = document.createElement('div');
  hdr.className = 'result-card-title';
  hdr.textContent = 'Statistics';
  card.appendChild(hdr);
  if (!Array.isArray(stats) && typeof stats === 'object' &&
      (stats.rows !== undefined || stats.missing_total !== undefined)) {
    const fields = [
      ['Rows', stats.rows], ['Columns', stats.columns],
      ['Missing cells', stats.missing_total], ['Duplicate rows', stats.duplicate_rows],
      ['Numeric cols', (stats.numeric_columns || []).length],
      ['Categorical cols', (stats.categorical_columns || []).length],
    ];
    let html = '<div class="stats-grid">';
    fields.forEach(([label, val]) => {
      html += `<div class="stat-tile"><div class="stat-tile-label">${label}</div>` +
              `<div class="stat-tile-value">${val ?? '—'}</div></div>`;
    });
    html += '</div>';
    if (stats.numeric_stats) html += renderStatTable(stats.numeric_stats);
    card.innerHTML += html;
  } else if (Array.isArray(stats)) {
    card.innerHTML += renderStatTable(stats);
  } else if (stats.matrix) {
    const labels = stats.labels || [];
    let html = '<div style="overflow-x:auto;"><table style="border-collapse:collapse;font-size:11px;"><thead><tr><th></th>';
    labels.forEach(l => { html += `<th style="padding:5px 8px;color:#555;font-size:10px;text-align:center;">${escHtml(l)}</th>`; });
    html += '</tr></thead><tbody>';
    stats.matrix.forEach((rowArr, i) => {
      html += `<tr><td style="padding:5px 8px;color:#555;font-size:10px;font-weight:600;">${escHtml(labels[i])}</td>`;
      rowArr.forEach(v => {
        const val   = Math.round(v * 100) / 100;
        const alpha = Math.min(Math.abs(v), 1);
        const bg    = v >= 0 ? `rgba(255,255,255,${(alpha*.22).toFixed(2)})` : `rgba(248,113,113,${(alpha*.28).toFixed(2)})`;
        html += `<td style="padding:5px 8px;text-align:center;background:${bg};color:#ccc;font-size:11px;">${val}</td>`;
      });
      html += '</tr>';
    });
    html += '</tbody></table></div>';
    card.innerHTML += html;
  }
  operationResults.appendChild(card);
}

function renderStatTable(records) {
  if (!records || !records.length) return '';
  const keys = Object.keys(records[0]);
  let html = '<div style="overflow-x:auto;margin-top:10px;"><table><thead><tr>';
  keys.forEach(k => { html += `<th>${escHtml(k)}</th>`; });
  html += '</tr></thead><tbody>';
  records.forEach(r => {
    html += '<tr>';
    keys.forEach(k => {
      let v = r[k];
      if (typeof v === 'number') v = isNaN(v) ? '—' : (Math.round(v * 1000) / 1000).toLocaleString();
      html += `<td>${v !== null && v !== undefined ? escHtml(String(v)) : '—'}</td>`;
    });
    html += '</tr>';
  });
  html += '</tbody></table></div>';
  return html;
}

function displayAIResponse(raw) {
  let parsed;
  try {
    parsed = typeof raw === 'string'
      ? JSON.parse(raw.replace(/```json/g, '').replace(/```/g, '').trim())
      : raw;
  } catch (e) { addMessage(String(raw), 'assistant'); return; }
  let msg = '<strong>Automated Analysis</strong><br><br>';
  if (parsed.summary) msg += parsed.summary + '<br><br>';
  if (parsed.suggestions && parsed.suggestions.length) {
    msg += '<strong>Recommendations:</strong><ul>';
    parsed.suggestions.forEach(s => { msg += `<li>${s}</li>`; });
    msg += '</ul>';
  }
  addMessage(msg, 'assistant');
  if (parsed.recommended_plots && parsed.recommended_plots.length) {
    const p = parsed.recommended_plots[0];
    addMessage(
      `${parsed.recommended_plots.length} chart suggestion(s). Try: "Make a ${p.type || 'bar'} chart` +
      `${p.x ? ' of ' + p.x : ''}${p.y ? ' vs ' + p.y : ''}"`,
      'assistant'
    );
  }
}

/* --------------------------------------------------------------------------
   Report downloads
   -------------------------------------------------------------------------- */
async function downloadReport(fmt) {
  if (!sessionId) { addMessage('Load a dataset first.', 'assistant'); return; }
  const names = { excel: 'Excel Report', pdf: 'PDF Report', csv: 'CSV Export' };
  addMessage(`Generating ${names[fmt] || fmt}…`, 'assistant');
  try {
    const res = await fetch(`${API_URL}/report/${fmt}`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ session_id: sessionId }),
    });
    if (!res.ok) {
      const d = await res.json();
      addMessage(`Report failed: ${d.error}`, 'assistant'); return;
    }
    const blob = await res.blob();
    const exts = { excel: '.xlsx', pdf: '.pdf', csv: '.csv' };
    const url  = window.URL.createObjectURL(blob);
    const a    = document.createElement('a');
    a.href = url;
    a.download = `cleansera_report${exts[fmt] || '.bin'}`;
    document.body.appendChild(a); a.click();
    document.body.removeChild(a);
    window.URL.revokeObjectURL(url);
    addMessage(`${names[fmt]} downloaded.`, 'assistant');
  } catch (err) {
    addMessage(`Report error: ${err.message}`, 'assistant');
  }
}

/* --------------------------------------------------------------------------
   Interview question generator
   -------------------------------------------------------------------------- */
async function loadInterviewQuestions() {
  if (!sessionId) { addMessage('Load a dataset first.', 'assistant'); return; }
  if (!interviewPanel || !interviewContent) return;

  addMessage('Generating data-engineering interview questions from your dataset…', 'assistant');

  try {
    const res  = await fetch(`${API_URL}/interview`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ session_id: sessionId }),
    });
    const data = await res.json();
    if (!data.success) { addMessage(`Interview error: ${data.error}`, 'assistant'); return; }

    renderInterviewPanel(data.questions, data.by_level);
    interviewPanel.classList.add('visible');
    setTimeout(() => interviewPanel.scrollIntoView({ behavior: 'smooth', block: 'start' }), 200);
    addMessage(`${data.total} interview questions generated across ${data.levels.length} levels. See the panel below.`, 'assistant');
  } catch (err) {
    addMessage(`Interview error: ${err.message}`, 'assistant');
  }
}

function renderInterviewPanel(questions, byLevel) {
  if (!interviewContent) return;
  const levelOrder   = ['Junior', 'Mid', 'Senior', 'Lead'];
  const levelClasses = { Junior: 'lvl-junior', Mid: 'lvl-mid', Senior: 'lvl-senior', Lead: 'lvl-lead' };

  let html = '';
  levelOrder.forEach(lvl => {
    const qs = byLevel[lvl];
    if (!qs || !qs.length) return;
    html += `<div class="interview-level">
      <div class="interview-level-header">
        <span class="lvl-badge ${levelClasses[lvl]}">${lvl}</span>
        ${qs.length} question${qs.length > 1 ? 's' : ''}
      </div>`;
    qs.forEach(q => {
      html += `<div class="interview-card">
        <div class="interview-card-head" onclick="toggleInterviewCard(this)">
          <div style="flex:1;">
            <div class="cat">${escHtml(q.category || '')}</div>
            <div class="qtext">${escHtml(q.question || '')}</div>
          </div>
          <div class="toggle">▼</div>
        </div>
        <div class="interview-card-body">
          <div class="interview-hint">💡 Hint: ${escHtml(q.hint || '')}</div>
          <div class="interview-answer">${escHtml(q.answer || '')}</div>
          ${q.data_ref ? `<div class="interview-dataref">Data reference: ${escHtml(q.data_ref)}</div>` : ''}
        </div>
      </div>`;
    });
    html += '</div>';
  });
  interviewContent.innerHTML = html;
}

function toggleInterviewCard(headEl) {
  const body = headEl.nextElementSibling;
  const tog  = headEl.querySelector('.toggle');
  if (!body) return;
  const isOpen = body.classList.contains('open');
  body.classList.toggle('open', !isOpen);
  if (tog) tog.textContent = isOpen ? '▼' : '▲';
}

/* --------------------------------------------------------------------------
   Undo / download
   -------------------------------------------------------------------------- */
async function undoLastAction() {
  if (!sessionId || isProcessing) return;
  try {
    const res  = await fetch(`${API_URL}/undo`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ session_id: sessionId }),
    });
    const data = await res.json();
    if (data.success) {
      // Use inline preview/profile from undo response — no extra round-trip needed
      if (data.preview) {
        currentPage = 1;
        totalRows   = data.total_rows || totalRows;
        totalPages  = Math.ceil(totalRows / rowsPerPage) || 1;
        displayData(data.preview);
        updatePaginationControls();
      } else {
        await loadPageData(currentPage);
      }
      if (data.profile)      updateColumnsList(data.profile);
      if (data.dataset_info) updateSidebarMeta(data.dataset_info);
      else                   fetchDatasetInfo(sessionId);
      addMessage('Action undone.', 'assistant');
    } else {
      addMessage(`Undo: ${data.error}`, 'assistant');
    }
  } catch (err) {
    addMessage(`Undo error: ${err.message}`, 'assistant');
  }
}

async function downloadCSV() {
  if (!sessionId) return;
  try {
    const res = await fetch(`${API_URL}/download`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ session_id: sessionId }),
    });
    if (res.ok) {
      const blob = await res.blob();
      const url  = window.URL.createObjectURL(blob);
      const a    = document.createElement('a');
      a.href = url; a.download = 'cleaned_data.csv';
      document.body.appendChild(a); a.click();
      document.body.removeChild(a);
      window.URL.revokeObjectURL(url);
      addMessage('Export complete.', 'assistant');
    } else {
      const d = await res.json();
      addMessage(`Download failed: ${d.error}`, 'assistant');
    }
  } catch (err) {
    addMessage(`Download error: ${err.message}`, 'assistant');
  }
}

/* --------------------------------------------------------------------------
   Helpers
   -------------------------------------------------------------------------- */
function addMessage(content, role) {
  if (!chatMessages) return;
  const div = document.createElement('div');
  div.className = `message ${role}-message`;
  div.innerHTML = content;
  chatMessages.appendChild(div);
  scrollToBottom();
}

function scrollToBottom() {
  requestAnimationFrame(() => {
    if (chatMessages) chatMessages.scrollTop = chatMessages.scrollHeight;
  });
}

function escHtml(str) {
  return String(str)
    .replace(/&/g, '&amp;').replace(/</g, '&lt;')
    .replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

window.addEventListener('error',              e => console.error('JS error:', e.error));
window.addEventListener('unhandledrejection', e => console.error('Unhandled:', e.reason));
