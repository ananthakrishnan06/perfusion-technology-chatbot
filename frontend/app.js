// Perfusion AI - Client Application Controller
// Cardiovascular Decision Support & Knowledge Workspace

localStorage.removeItem('perfusion_user'); // Remove tokens saved by earlier releases.

const state = {
  activeView: 'home',
  selectedDepth: 'detailed',
  chatDepth: 'detailed',
  chatHistory: [],
  isChatSending: false,
  currentCitations: [],
  currentAnswer: null,
  documents: [],
  isQuerying: false,
  activeDocId: null,
  activeDocName: null,
  currentConversationId: null,
  user: null,
  authConfig: { google_client_id: '', enabled: false, mode: 'setup_required' },
};

function getAuthHeaders(extraHeaders = {}) {
  return { ...extraHeaders, 'X-Perfusion-Session': 'cookie' };
}

let sessionRefreshPromise = null;

function refreshBrowserSession() {
  if (!sessionRefreshPromise) {
    sessionRefreshPromise = fetch(apiEndpoint('/api/v1/auth/refresh'), {
      method: 'POST', headers: getAuthHeaders(), credentials: 'include'
    }).finally(() => { sessionRefreshPromise = null; });
  }
  return sessionRefreshPromise.then(response => response.clone());
}

async function apiFetch(path, options = {}) {
  const request = { ...options, headers: getAuthHeaders(options.headers), credentials: 'include' };
  const response = await fetch(apiEndpoint(path), request);
  if (response.status !== 401 || path.startsWith('/api/v1/auth/')) return response;
  const refreshed = await refreshBrowserSession();
  if (!refreshed.ok) return response;
  const restoredUser = await refreshed.json();
  if (state.user?.sub && state.user.sub !== restoredUser.sub) {
    setAuthenticatedUser(restoredUser);
    return response;
  }
  if (state.user) {
    state.user = restoredUser;
    renderAuthUI();
  }
  return fetch(apiEndpoint(path), request);
}

let conversationFetchSeq = 0;
let conversationLoadSeq = 0;
let isConversationLoading = false;
let activeChatRequest = null;
let documentFetchSeq = 0;
let loginLoadingInterval = null;
let authCheckPending = true;
let authClickListenerInstalled = false;

function showLoginLoading(
  title = "Signing in with Google...",
  desc = "Verifying your Google credentials and isolating your clinical workspace...",
  statusText = "Authenticating session..."
) {
  const overlay = document.getElementById('login-loading-overlay');
  const titleEl = document.getElementById('login-loading-title');
  const descEl = document.getElementById('login-loading-desc');
  const statusEl = document.getElementById('login-loading-status');
  const barEl = document.getElementById('login-loading-bar');

  if (titleEl) titleEl.textContent = title;
  if (descEl) descEl.textContent = desc;
  if (statusEl) statusEl.textContent = statusText;

  if (overlay) {
    overlay.style.opacity = '1';
    overlay.classList.remove('hidden');
    overlay.classList.add('flex');
    if (window.lucide) lucide.createIcons();
  }

  // Smoothly increment progress bar towards 92%
  if (barEl) {
    let p = 25;
    barEl.style.width = `${p}%`;
    if (loginLoadingInterval) clearInterval(loginLoadingInterval);
    loginLoadingInterval = setInterval(() => {
      if (p < 92) {
        p += Math.random() * 8 + 3;
        barEl.style.width = `${Math.min(92, Math.round(p))}%`;
      }
    }, 200);
  }
}

function hideLoginLoading() {
  if (loginLoadingInterval) {
    clearInterval(loginLoadingInterval);
    loginLoadingInterval = null;
  }
  const barEl = document.getElementById('login-loading-bar');
  if (barEl) barEl.style.width = '100%';

  const overlay = document.getElementById('login-loading-overlay');
  if (overlay) {
    overlay.style.transition = 'opacity 0.28s ease-out';
    overlay.style.opacity = '0';
    setTimeout(() => {
      overlay.classList.add('hidden');
      overlay.classList.remove('flex');
      overlay.style.opacity = '';
      overlay.style.transition = '';
      if (barEl) barEl.style.width = '35%';
    }, 290);
  }
}

function setAuthenticatedUser(newUser) {
  hideLoginLoading();
  if (!newUser || !newUser.sub) return;
  if (state.user && state.user.sub !== newUser.sub) clearAuthenticatedUser();
  state.user = newUser;
  if (newUser.role === 'admin') {
    window.location.replace('/api/v1/admin/page');
    return;
  }

  // Restore user-scoped conversation ID and active thread UI
  const userKey = `perfusion_current_conv_id_${newUser.sub}`;
  state.currentConversationId = localStorage.getItem(userKey) || null;

  renderAuthUI();
  bypassLoginToGuest();
  const savedView = localStorage.getItem(`perfusion_view_${newUser.sub}`);
  const restoredView = ['home', 'chat', 'library', 'calculators', 'cases'].includes(savedView) ? savedView : 'home';
  switchView(restoredView);
  if (restoredView !== 'library') loadDocuments();
  loadConversationsList();
  if (state.currentConversationId) {
    loadConversationSession(state.currentConversationId, false, false);
  }
}

function clearAuthenticatedUser() {
  hideLoginLoading();
  conversationFetchSeq++;

  localStorage.removeItem('perfusion_user');
  localStorage.removeItem('perfusion_current_conv_id');
  if (state.user && state.user.sub) {
    localStorage.removeItem(`perfusion_current_conv_id_${state.user.sub}`);
  }

  state.user = null;
  switchView('home');
  documentFetchSeq++;
  state.documents = [];
  populateSourceFilters();
  document.getElementById('documents-table-body')?.replaceChildren();
  state.currentConversationId = null;
  state.chatHistory = [];

  clearChat(false);
  loadConversationsList();
  renderAuthUI();
}

// Dynamic API Endpoint Resolver (supports Vercel proxy rewrite & direct Azure App Service routing)
function apiEndpoint(path) {
  const base = (window.PERFUSION_CONFIG && window.PERFUSION_CONFIG.API_BASE_URL)
    || '';
  if (!path.startsWith('/')) path = '/' + path;
  if (!base) return path;
  return `${base.replace(/\/+$/, '')}${path}`;
}

// Resilient API Error String Extractor (eliminates [object Object] forever)
function extractErrorMessage(errData, fallbackMsg = 'Request could not be completed') {
  if (!errData) return fallbackMsg;
  if (typeof errData === 'string') return errData;
  if (Array.isArray(errData.detail)) {
    const list = errData.detail.map(d => {
      if (!d) return '';
      if (typeof d === 'string') return d;
      return d.msg || d.message || JSON.stringify(d);
    }).filter(Boolean);
    if (list.length > 0) return list.join('; ');
  }
  if (typeof errData.detail === 'string' && errData.detail.trim()) return errData.detail.trim();
  if (errData.detail && typeof errData.detail === 'object') {
    if (typeof errData.detail.message === 'string') return errData.detail.message;
    return JSON.stringify(errData.detail);
  }
  if (typeof errData.message === 'string' && errData.message.trim()) return errData.message.trim();
  if (errData.message && typeof errData.message === 'object') return JSON.stringify(errData.message);
  if (typeof errData.error === 'string' && errData.error.trim()) return errData.error.trim();
  return fallbackMsg;
}

// ==========================================
// 1. INITIALIZATION & HEALTH CHECK
// ==========================================
document.addEventListener('DOMContentLoaded', async () => {
  if (window.lucide) {
    lucide.createIcons();
  }

  const urlParams = new URLSearchParams(window.location.search);
  const authReady = finishGoogleRedirect().then(() => initAuth(urlParams.has('code'))).catch(error => {
    console.debug('Session initialization failed', error);
  });
  checkHealth();
  setupKeyboardShortcuts();
  calculateBSA();
  calculateFlowRate();

  // Auto-resize chat textarea for multi-line and large prompts
  const chatInputEl = document.getElementById('chat-input');
  if (chatInputEl) {
    chatInputEl.addEventListener('input', () => {
      chatInputEl.style.height = 'auto';
      chatInputEl.style.height = Math.min(chatInputEl.scrollHeight, 220) + 'px';
    });
  }

  await authReady;
  // Control initial view based on auth session
  if (state.user && state.user.authenticated) {
    if (state.user.role === 'admin') return;
    bypassLoginToGuest();
    const requestedView = urlParams.get('view');
    if (requestedView) {
      const viewMap = { 'study': 'cases', 'exam': 'cases', 'cases': 'cases', 'chat': 'chat', 'library': 'library', 'calculators': 'calculators', 'home': 'home' };
      const mapped = viewMap[requestedView.toLowerCase()];
      if (mapped) {
        switchView(mapped);
      }
    }
  } else if (authCheckPending) {
    const loading = document.getElementById('session-loading');
    if (loading) loading.textContent = 'Checking your session. Reconnecting…';
    const retry = setInterval(async () => {
      if (state.user) { clearInterval(retry); return; }
      await initAuth();
      if (state.user || !authCheckPending) {
        clearInterval(retry);
        if (!state.user) openLoginScreen();
      }
    }, 5000);
  } else {
    openLoginScreen();
  }

  setInterval(checkBrowserSession, 60000);
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'visible' && state.user && state.activeView === 'library') loadDocuments();
  });

  // Initialize PWA Service Worker & Install Prompt Flow
  registerServiceWorker();
  initPwaInstallFlow();

  // Mobile PWA Viewport, Virtual Keyboard & Touch Optimization
  setupVisualViewportSync();
  setupMobileKeyboardHandling();
  setupMobileSwipeGestures();
});

let isBackendLoading = false;
let backendHealthPollingTimer = null;
let backendLoadingProgressInterval = null;

function showBackendLoading(
  title = "Connecting to the server...",
  desc = "Please wait while the clinical service becomes available."
) {
  isBackendLoading = true;
  const banner = document.getElementById('backend-loading-banner');
  const titleEl = document.getElementById('backend-loading-title');
  const descEl = document.getElementById('backend-loading-desc');
  const loginAlert = document.getElementById('login-backend-alert');
  const healthDot = document.getElementById('health-dot');
  const healthStatus = document.getElementById('health-status');

  if (titleEl) titleEl.textContent = title;
  if (descEl) descEl.textContent = desc;
  if (banner) {
    banner.classList.remove('hidden');
    banner.classList.add('flex');
    if (window.lucide) lucide.createIcons();
  }
  if (loginAlert) loginAlert.classList.remove('hidden');

  if (healthDot) healthDot.className = 'w-2 h-2 rounded-full bg-amber-400 animate-ping';
  if (healthStatus) healthStatus.textContent = 'Backend Loading...';

  // Animate progress bar across ~35 seconds
  const progressBar = document.getElementById('backend-loading-progress');
  if (progressBar && !backendLoadingProgressInterval) {
    let p = 25;
    progressBar.style.width = `${p}%`;
    backendLoadingProgressInterval = setInterval(() => {
      if (p < 92) {
        p += Math.random() * 4 + 1.5;
        progressBar.style.width = `${Math.min(92, Math.round(p))}%`;
      }
    }, 1000);
  }
}

function hideBackendLoading(connectedMsg = "Backend connected and ready!") {
  isBackendLoading = false;
  if (backendLoadingProgressInterval) {
    clearInterval(backendLoadingProgressInterval);
    backendLoadingProgressInterval = null;
  }

  const progressBar = document.getElementById('backend-loading-progress');
  if (progressBar) progressBar.style.width = '100%';

  const banner = document.getElementById('backend-loading-banner');
  const titleEl = document.getElementById('backend-loading-title');
  const descEl = document.getElementById('backend-loading-desc');
  const loginAlert = document.getElementById('login-backend-alert');

  if (titleEl) titleEl.textContent = "Backend Online";
  if (descEl) descEl.textContent = connectedMsg;
  if (loginAlert) loginAlert.classList.add('hidden');

  const healthDot = document.getElementById('health-dot');
  const healthStatus = document.getElementById('health-status');
  if (healthDot) healthDot.className = 'w-2 h-2 rounded-full bg-emerald-500 animate-pulse';
  if (healthStatus) healthStatus.textContent = 'System Online';

  setTimeout(() => {
    if (banner && !isBackendLoading) {
      banner.classList.add('hidden');
      banner.classList.remove('flex');
    }
  }, 1600);
}

async function refreshBackendData(forceConfigRefresh = false) {
  // Refresh auth config if not already loaded or after waking from cold start
  try {
    if (typeof fetchAuthConfig === 'function' && (forceConfigRefresh || !authConfigLoaded)) {
      await fetchAuthConfig(forceConfigRefresh);
    }
  } catch (e) {
    console.debug('Failed to refresh auth config', e);
  }
}

async function checkHealth() {
  const dot = document.getElementById('health-dot');
  const status = document.getElementById('health-status');

  // If health check takes longer than 1.2s, display the backend loading notification immediately
  const slowTimer = setTimeout(() => {
    showBackendLoading();
  }, 1200);

  try {
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 7000);

    const res = await apiFetch('/health', { signal: controller.signal });
    clearTimeout(timeoutId);
    clearTimeout(slowTimer);

    if (res.ok) {
      const wasLoading = isBackendLoading;
      if (backendHealthPollingTimer) {
        clearInterval(backendHealthPollingTimer);
        backendHealthPollingTimer = null;
      }
      hideBackendLoading();
      refreshBackendData(wasLoading);
      return true;
    } else {
      throw new Error(`Health check returned status ${res.status}`);
    }
  } catch (err) {
    clearTimeout(slowTimer);
    showBackendLoading();

    // Start background polling every 3 seconds until server wakes up
    if (!backendHealthPollingTimer) {
      backendHealthPollingTimer = setInterval(async () => {
        try {
          const res = await apiFetch('/health');
          if (res.ok) {
            clearInterval(backendHealthPollingTimer);
            backendHealthPollingTimer = null;
            hideBackendLoading();
            refreshBackendData(true);
            if (state.user) loadConversationsList();
          }
        } catch (e) {
          // Still waiting for backend spin-up
        }
      }, 3000);
    }
    return false;
  }
}

function setupKeyboardShortcuts() {
  document.addEventListener('keydown', (e) => {
    // Command/Ctrl + K to focus search / chat input
    if ((e.metaKey || e.ctrlKey) && e.key === 'k') {
      e.preventDefault();
      const topSearch = document.getElementById('top-quick-search') || document.getElementById('chat-input');
      if (topSearch) {
        topSearch.focus();
        if (typeof topSearch.select === 'function') topSearch.select();
      }
    }
  });
}

// ==========================================
// ==========================================
// 2. NAVIGATION & VIEW SWITCHING (DESKTOP + MOBILE)
// ==========================================
function toggleMobileSidebar() {
  const sidebar = document.getElementById('app-sidebar');
  const backdrop = document.getElementById('sidebar-backdrop');
  if (!sidebar) return;
  const isClosed = sidebar.classList.contains('-translate-x-full');
  if (isClosed) {
    sidebar.classList.remove('-translate-x-full');
    if (backdrop) backdrop.classList.remove('hidden');
    closeConversationsDrawer();
    closeCitationDrawer();
  } else {
    sidebar.classList.add('-translate-x-full');
    if (backdrop) backdrop.classList.add('hidden');
  }
}

function closeMobileSidebar() {
  const sidebar = document.getElementById('app-sidebar');
  const backdrop = document.getElementById('sidebar-backdrop');
  if (sidebar) sidebar.classList.add('-translate-x-full');
  if (backdrop) backdrop.classList.add('hidden');
}

function switchView(viewName) {
  state.activeView = viewName;
  if (state.user?.sub) localStorage.setItem(`perfusion_view_${state.user.sub}`, viewName);
  closeMobileSidebar();

  const contentScrollArea = document.getElementById('content-scroll-area');
  const viewChat = document.getElementById('view-chat');

  if (viewName === 'chat') {
    if (contentScrollArea) contentScrollArea.classList.add('hidden');
    if (viewChat) viewChat.classList.remove('hidden');
  } else {
    if (viewChat) viewChat.classList.add('hidden');
    if (contentScrollArea) contentScrollArea.classList.remove('hidden');

    const views = ['home', 'cases', 'library', 'calculators'];
    views.forEach(v => {
      const el = document.getElementById(`view-${v}`);
      if (el) {
        if (v === viewName) {
          el.classList.remove('hidden');
        } else {
          el.classList.add('hidden');
        }
      }
    });
  }

  // Desktop Sidebar Nav buttons
  const navBtns = {
    home: document.getElementById('nav-home'),
    chat: document.getElementById('nav-chat'),
    library: document.getElementById('nav-library'),
    calculators: document.getElementById('nav-calculators'),
    cases: document.getElementById('nav-cases'),
  };

  const activeClasses = ['bg-white', 'shadow-sm', 'border', 'border-subtleborder', 'text-darktext'];
  const inactiveClasses = ['text-neutral-600', 'hover:text-darktext', 'hover:bg-neutral-100/60'];

  Object.entries(navBtns).forEach(([key, btn]) => {
    if (!btn) return;
    if (key === viewName) {
      btn.classList.add(...activeClasses);
      btn.classList.remove(...inactiveClasses);
    } else {
      btn.classList.remove(...activeClasses);
      btn.classList.add(...inactiveClasses);
    }
  });

  // Mobile Header Title Sync
  const mobileTitles = {
    home: 'Perfusion AI',
    chat: 'Ask Perfusion AI',
    library: 'Knowledge Library',
    calculators: 'Calculators',
    cases: 'Exam MCQs'
  };
  const mobileTitleEl = document.getElementById('mobile-header-title');
  if (mobileTitleEl && mobileTitles[viewName]) {
    mobileTitleEl.textContent = mobileTitles[viewName];
  }

  // Mobile Bottom Navigation Dock Sync
  const bnavBtns = {
    home: document.getElementById('bnav-home'),
    chat: document.getElementById('bnav-chat'),
    library: document.getElementById('bnav-library'),
    calculators: document.getElementById('bnav-calculators'),
    cases: document.getElementById('bnav-cases')
  };
  Object.entries(bnavBtns).forEach(([key, btn]) => {
    if (!btn) return;
    if (key === viewName) {
      btn.className = 'flex flex-col items-center justify-center py-1 px-2 rounded-xl transition text-neutral-900 font-semibold cursor-pointer active:scale-95';
    } else {
      btn.className = 'flex flex-col items-center justify-center py-1 px-2 rounded-xl transition text-neutral-400 hover:text-neutral-700 font-normal cursor-pointer active:scale-95';
    }
  });

  if (viewName === 'chat') {
    const chatInput = document.getElementById('chat-input');
    if (chatInput && window.innerWidth >= 768) setTimeout(() => chatInput.focus(), 150);
    scrollChatToBottom();
  } else if (viewName === 'library') {
    loadDocuments();
    if (contentScrollArea) contentScrollArea.scrollTo({ top: 0, behavior: 'smooth' });
  } else if (viewName === 'calculators') {
    calculateBSA();
    calculateFlowRate();
    if (contentScrollArea) contentScrollArea.scrollTo({ top: 0, behavior: 'smooth' });
  } else {
    if (contentScrollArea) contentScrollArea.scrollTo({ top: 0, behavior: 'smooth' });
  }

  if (window.lucide) lucide.createIcons();
}

// ==========================================
// 3. DEPTH TOGGLE
// ==========================================
function setDepth(depth) {
  state.selectedDepth = depth;
  const depths = ['overview', 'detailed', 'student'];
  depths.forEach(d => {
    const btn = document.getElementById(`depth-${d}`);
    if (btn) {
      if (d === depth) {
        btn.className = 'px-2.5 py-1 rounded-md bg-sand font-semibold text-neutral-900 shadow-sm transition';
      } else {
        btn.className = 'px-2.5 py-1 rounded-md text-neutral-600 hover:text-darktext transition';
      }
    }
  });
}

// ==========================================
// 4. MAIN QUERY EXECUTION (PERFUSION AI)
// ==========================================
function setQueryAndExecute(text, docId = null, docName = null) {
  state.activeDocId = docId || null;
  state.activeDocName = docName || null;
  const sub = document.getElementById('chat-session-subtitle');
  if (sub && !state.currentConversationId) {
    if (state.activeDocName) {
      sub.textContent = `Scoped to: ${state.activeDocName}`;
      sub.className = 'text-[11px] text-amber-900 font-mono-code mt-0.5 truncate max-w-md font-semibold';
    } else {
      sub.textContent = 'Evidence Grounded • 799-Page Textbook Active';
      sub.className = 'text-[11px] text-neutral-500 font-mono-code mt-0.5 truncate max-w-md';
    }
  }
  switchView('chat');
  setTimeout(() => {
    sendSuggestedMessage(text);
  }, 50);
}

function setQueryAndFocus(text) {
  switchView('chat');
  setTimeout(() => {
    const input = document.getElementById('chat-input');
    if (input) {
      input.value = text;
      input.focus();
    }
  }, 50);
}

function handleTopSearch(event) {
  if (event.key === 'Enter') {
    event.preventDefault();
    const query = event.target.value.trim();
    if (!query) return;
    setQueryAndExecute(query);
  }
}

async function executeQuery() {
  const input = document.getElementById('main-query-input') || document.getElementById('chat-input');
  const query = input ? input.value.trim() : '';
  if (!query) return;
  setQueryAndExecute(query);
}


// ==========================================
// 4B. CONVERSATIONAL CHATROOM ENGINE (MULTI-TURN)
// ==========================================
function setChatDepth(depth) {
  state.chatDepth = depth;
  const depths = ['overview', 'detailed', 'student'];
  depths.forEach(d => {
    const btn = document.getElementById(`chat-depth-${d}`);
    if (btn) {
      if (d === depth) {
        btn.className = 'px-2 py-0.5 rounded-md bg-sand font-semibold text-neutral-900 shadow-sm transition text-[11px]';
      } else {
        btn.className = 'px-2 py-0.5 rounded-md text-neutral-600 hover:text-darktext transition text-[11px]';
      }
    }
  });
}

function scrollChatToBottom() {
  const container = document.getElementById('chat-messages');
  if (container) {
    container.scrollTo({ top: container.scrollHeight, behavior: 'smooth' });
  }
}

function handleChatKeyDown(event) {
  if (event.key === 'Enter' && !event.shiftKey) {
    event.preventDefault();
    sendChatMessage();
  }
}

function sendSuggestedMessage(text) {
  const input = document.getElementById('chat-input');
  if (input) input.value = text;
  sendChatMessage();
}

function escapeHtml(text) {
  const map = {
    '&': '&amp;',
    '<': '&lt;',
    '>': '&gt;',
    '"': '&quot;',
    "'": '&#039;'
  };
  return String(text).replace(/[&<>"']/g, m => map[m]);
}

function markdownToSafeHtml(text) {
  if (!text) return '';
  let rawHtml = '';
  try {
    if (window.marked && typeof window.marked.parse === 'function') {
      rawHtml = window.marked.parse(text);
    } else if (typeof marked !== 'undefined' && typeof marked.parse === 'function') {
      rawHtml = marked.parse(text);
    } else {
      rawHtml = escapeHtml(text).replace(/\n/g, '<br>');
    }
  } catch (e) {
    rawHtml = escapeHtml(text).replace(/\n/g, '<br>');
  }

  if (window.DOMPurify && typeof window.DOMPurify.sanitize === 'function') {
    return DOMPurify.sanitize(rawHtml, {
      ALLOWED_TAGS: ['p', 'br', 'strong', 'em', 'b', 'i', 'sup', 'sub', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6',
        'ul', 'ol', 'li', 'blockquote', 'code', 'pre', 'hr', 'table', 'thead', 'tbody', 'tr', 'td', 'th', 'a'],
      ALLOWED_ATTR: ['href', 'title'], ALLOW_DATA_ATTR: false
    });
  }
  return escapeHtml(text).replace(/\n/g, '<br>');
}

function stripModelCitationArtifacts(text, streaming = false) {
  if (!text) return '';
  let cleaned = String(text)
    .replace(/\u3010[^\u3011\n]*\u3011/g, '')
    .replace(/\u3016[^\u3017\n]*\u3017/g, '');
  if (streaming) {
    cleaned = cleaned.replace(/[\u3010\u3016][^\u3011\u3017\n]*$/, '');
  } else {
    cleaned = cleaned.replace(/[\u3010\u3011\u3016\u3017]/g, '');
  }
  return cleaned
    .replace(/[ \t]+([.,])/g, '$1')
    .replace(/([^\n \t])[ \t]{2,}/g, '$1 ');
}

function renderMarkdownSafely(text, streaming = false) {
  text = stripModelCitationArtifacts(text, streaming);
  if (!text || !window.katex || !/[$\\]/.test(text)) return markdownToSafeHtml(text);
  // Protect formulas from Markdown's escape and emphasis rules. Only restore
  // them inside text nodes, after sanitizing the surrounding Markdown.
  let prefix = 'PERFUSIONMATH';
  while (text.includes(prefix)) prefix += 'X';
  const formulas = [];
  const marker = (tex, displayMode) => {
    formulas.push({ tex, displayMode });
    return prefix + formulas.length + 'END';
  };
  const parts = /(`+)[\s\S]*?\1|\\\$|\$\$([\s\S]+?)\$\$|\\\[([\s\S]+?)\\\]|\\\(([\s\S]+?)\\\)|\$(?![\s$])((?:\\.|[^$\\\n])+?)(?<!\s)\$(?!\d)/g;
  let prepared = text.replace(parts, (whole, code, block, brackets, parens, inline) => {
    const tex = block ?? brackets ?? parens ?? inline;
    return tex === undefined ? whole : marker(tex, block !== undefined || brackets !== undefined);
  });
  if (streaming) {
    // A token can arrive halfway through a formula. Leave prices like $25 visible.
    prepared = prepared.replace(/(?<![\\$])(?:\$\$|\\\[|\\\(|\$(?=[A-Za-z\\]))[^$\x60\n]*$/, '…');
  }
  const html = markdownToSafeHtml(prepared);
  if (!formulas.length) return html;
  const container = document.createElement('template');
  container.innerHTML = html;
  const walker = document.createTreeWalker(container.content, NodeFilter.SHOW_TEXT);
  const nodes = [];
  while (walker.nextNode()) {
    if (walker.currentNode.nodeValue.includes(prefix)) nodes.push(walker.currentNode);
  }
  const pattern = new RegExp(prefix + '(\\d+)END', 'g');
  for (const node of nodes) {
    const pieces = node.nodeValue.split(pattern);
    const fragment = document.createDocumentFragment();
    pieces.forEach((piece, index) => {
      if (index % 2 === 0) return fragment.append(piece);
      const formula = formulas[Number(piece) - 1];
      if (!formula) return fragment.append(prefix + piece + 'END');
      const { tex, displayMode } = formula;
      const span = document.createElement('span');
      try {
        window.katex.render(tex, span, { output: 'mathml', displayMode, trust: false, maxSize: 10 });
      } catch {
        span.textContent = tex;
      }
      fragment.append(span);
    });
    node.replaceWith(fragment);
  }
  return container.innerHTML;
}
window.renderMarkdownSafely = renderMarkdownSafely;

// ==========================================
// VOICE INPUT (SPEECH-TO-TEXT)
// ==========================================
let voiceRecognition = null;
let mediaRecorder = null;
let audioChunks = [];
let isVoiceRecording = false;

function setVoiceRecordingUI(isRecording, statusText = 'Listening... Speak now') {
  isVoiceRecording = isRecording;
  const btn = document.getElementById('btn-voice-input');
  const indicator = document.getElementById('voice-status-indicator');
  const defaultHint = document.getElementById('default-input-hint');
  const statusSpan = document.getElementById('voice-status-text');

  if (isRecording) {
    if (btn) {
      btn.className = 'bg-red-50 text-red-600 border border-red-300 ring-2 ring-red-400/40 rounded-xl p-2.5 flex-shrink-0 transition active:scale-95 shadow-xs cursor-pointer relative animate-pulse';
      btn.title = 'Stop listening';
    }
    if (indicator) {
      indicator.classList.remove('hidden');
      indicator.classList.add('flex');
    }
    if (defaultHint) defaultHint.classList.add('hidden');
    if (statusSpan) statusSpan.textContent = statusText;
  } else {
    if (btn) {
      btn.className = 'bg-white hover:bg-[#F5EFE6] text-neutral-700 hover:text-neutral-900 border border-subtleborder rounded-xl p-2.5 flex-shrink-0 transition active:scale-95 shadow-xs cursor-pointer relative';
      btn.title = 'Voice input (Click to speak)';
    }
    if (indicator) {
      indicator.classList.add('hidden');
      indicator.classList.remove('flex');
    }
    if (defaultHint) defaultHint.classList.remove('hidden');
  }
  if (window.lucide) lucide.createIcons();
}

function toggleVoiceInput() {
  if (isVoiceRecording) {
    stopVoiceInput();
    return;
  }
  startVoiceInput();
}

function startVoiceInput() {
  const chatInput = document.getElementById('chat-input');
  const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;

  if (SpeechRecognition) {
    try {
      voiceRecognition = new SpeechRecognition();
      voiceRecognition.continuous = true;
      voiceRecognition.interimResults = true;
      voiceRecognition.lang = 'en-US';

      let initialText = chatInput ? chatInput.value : '';
      if (initialText && !initialText.endsWith(' ')) initialText += ' ';

      voiceRecognition.onstart = () => {
        setVoiceRecordingUI(true, 'Listening... Speak now');
      };

      voiceRecognition.onresult = (event) => {
        let interimTranscript = '';
        let finalTranscript = '';

        for (let i = 0; i < event.results.length; ++i) {
          const item = event.results[i];
          if (item.isFinal) {
            finalTranscript += item[0].transcript;
          } else {
            interimTranscript += item[0].transcript;
          }
        }

        if (chatInput) {
          const spoken = [finalTranscript.trim(), interimTranscript.trim()].filter(Boolean).join(' ');
          chatInput.value = (initialText + spoken).trimStart();
          chatInput.style.height = 'auto';
          chatInput.style.height = Math.min(chatInput.scrollHeight, 220) + 'px';
        }
      };

      voiceRecognition.onerror = (event) => {
        console.warn('SpeechRecognition error:', event.error);
        if (event.error === 'not-allowed') {
          showToastNotification('Microphone permission denied. Please allow microphone access in your browser settings.', 'error');
        } else if (event.error !== 'no-speech') {
          showToastNotification(`Voice input: ${event.error}`, 'error');
        }
        stopVoiceInput();
      };

      voiceRecognition.onend = () => {
        setVoiceRecordingUI(false);
      };

      voiceRecognition.start();
      return;
    } catch (e) {
      console.warn('Failed to start Web Speech API, falling back to MediaRecorder:', e);
    }
  }

  // Fallback: MediaRecorder + Groq Whisper (/api/v1/chat/transcribe)
  if (navigator.mediaDevices && navigator.mediaDevices.getUserMedia) {
    navigator.mediaDevices.getUserMedia({ audio: true })
      .then(stream => {
        audioChunks = [];
        const recorder = new MediaRecorder(stream);
        mediaRecorder = recorder;
        recorder.ondataavailable = (e) => {
          if (e.data.size > 0) audioChunks.push(e.data);
        };
        recorder.onstop = async () => {
          if (mediaRecorder === recorder) mediaRecorder = null;
          stream.getTracks().forEach(track => track.stop());
          const audioBlob = new Blob(audioChunks, { type: recorder.mimeType || 'audio/webm' });
          if (audioBlob.size < 100) return;

          setVoiceRecordingUI(false);
          showToastNotification('Transcribing speech with Groq Whisper...', 'info');

          try {
            const formData = new FormData();
            formData.append('file', audioBlob, 'voice.webm');
            const resp = await apiFetch('/api/v1/chat/transcribe', {
              method: 'POST',
              body: formData
            });
            if (!resp.ok) {
              const err = await resp.json().catch(() => ({}));
              throw new Error(extractErrorMessage(err, 'Transcription failed'));
            }
            const data = await resp.json();
            if (data.text && chatInput) {
              chatInput.value = (chatInput.value ? chatInput.value + ' ' : '') + data.text;
              chatInput.style.height = 'auto';
              chatInput.style.height = Math.min(chatInput.scrollHeight, 220) + 'px';
              chatInput.focus();
            }
          } catch (transcribeErr) {
            showToastNotification(`Transcription error: ${transcribeErr.message}`, 'error');
          }
        };

        mediaRecorder.start();
        setVoiceRecordingUI(true, 'Recording audio... Speak now (click mic to stop)');
      })
      .catch(err => {
        console.error('Microphone access denied:', err);
        showToastNotification('Could not access microphone. Please enable mic permissions in your browser.', 'error');
        setVoiceRecordingUI(false);
      });
  } else {
    showToastNotification('Voice input is not supported in this browser. Please use Chrome, Edge, or Safari.', 'error');
  }
}

function stopVoiceInput() {
  if (voiceRecognition) {
    try { voiceRecognition.stop(); } catch (e) {}
    voiceRecognition = null;
  }
  if (mediaRecorder && mediaRecorder.state !== 'inactive') {
    try { mediaRecorder.stop(); } catch (e) {}
    mediaRecorder = null;
  }
  setVoiceRecordingUI(false);
}

function cancelChatRequest() {
  if (!activeChatRequest) return;
  activeChatRequest.abort();
  activeChatRequest = null;
  state.isChatSending = false;
  hideBackendLoading();
}

async function sendChatMessage() {
  if (isVoiceRecording) stopVoiceInput();
  if (state.isChatSending || isConversationLoading) return;

  const input = document.getElementById('chat-input');
  const query = input ? input.value.trim() : '';
  if (!query) return;

  const chatMessages = document.getElementById('chat-messages');
  if (!chatMessages) return;

  state.isChatSending = true;
  const request = new AbortController();
  activeChatRequest = request;
  const requestTimeout = setTimeout(() => {
    request.abort(new Error('The reply took too long. Please try again.'));
  }, 120000);
  state.currentCitations = [];
  input.value = '';
  input.style.height = 'auto';

  // 1. Append User Message Bubble
  const userMsgEl = document.createElement('div');
  userMsgEl.className = 'flex justify-end';
  userMsgEl.innerHTML = `
    <div class="bg-[#18181B] text-white rounded-2xl rounded-tr-sm px-4 py-3 text-xs max-w-xl leading-relaxed shadow-xs space-y-1">
      <div class="flex items-center justify-between text-[10px] text-neutral-400 font-mono-code mb-1">
        <span>You</span>
        <span>${new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}</span>
      </div>
      <p class="whitespace-pre-wrap">${escapeHtml(query)}</p>
    </div>
  `;
  chatMessages.appendChild(userMsgEl);

  // 2. Append Typing Indicator Bubble
  const typingIndicator = document.createElement('div');
  typingIndicator.id = 'chat-typing-indicator';
  typingIndicator.className = 'flex items-start space-x-3 max-w-2xl';
  typingIndicator.innerHTML = `
    <div class="w-8 h-8 rounded-lg bg-[#18181B] text-amber-300 flex items-center justify-center flex-shrink-0 mt-0.5 shadow-xs">
      <i data-lucide="activity" class="w-4 h-4"></i>
    </div>
    <div class="bg-white border border-subtleborder rounded-2xl rounded-tl-sm px-4 py-3 shadow-xs flex items-center space-x-2 text-xs text-neutral-600">
      <span class="inline-block w-2 h-2 rounded-full bg-amber-500 animate-pulse"></span>
      <span id="chat-typing-text" class="font-mono-code text-[11px]">Consulting clinical literature & formulating evidence-based reply...</span>
    </div>
  `;
  chatMessages.appendChild(typingIndicator);
  scrollChatToBottom();
  if (window.lucide) lucide.createIcons();

  // Keep the typing indicator visible while the server prepares the first event.
  const chatLoadingTimer = setTimeout(() => {
    if (activeChatRequest !== request) return;
    const typingText = document.getElementById('chat-typing-text');
    if (typingText) {
      typingText.textContent = 'Waiting for your reply…';
    }
  }, 2200);

  // 3. Format prompt with depth context
  let formattedQuery = query;
  const isSimplificationRequest = /\b(easier|simpler|simplify|simple|beginner|plain english)\b/i.test(query);
  const hasExamMarks = /(?:\b|\()(\d{1,2})\s*(?:marks?|mark|[Mm])\b(?:\))?/i.test(query);
  const isLongOrMultiPart = query.length > 180 || query.split(/\s+/).length >= 25 || query.includes('\n');

  if (isSimplificationRequest) {
    formattedQuery += "\n\n[Instruction: Explain the established concepts from the previous turn in very simple, easy-to-understand terms with clear bullet points. Avoid complex jargon and keep it intuitive for a beginner student.]";
  } else if (hasExamMarks) {
    formattedQuery += "\n\n[Instruction: Format as an authentic university examination answer calibrated for the specified marks (200 handwritten words/page standard). Adhere to the required structure and word count.]";
  } else if (isLongOrMultiPart) {
    formattedQuery += "\n\n[Instruction: Provide a comprehensive, in-depth, and well-structured answer addressing all components and sub-questions of the prompt in full detail based strictly on the clinical text.]";
  } else if (state.chatDepth === 'student') {
    formattedQuery += "\n\n[Instruction: Provide a structured educational breakdown with key definitions, formulas, and clinical pearls strictly derived from the text.]";
  } else if (state.chatDepth === 'overview') {
    formattedQuery += "\n\n[Instruction: Provide a high-yield bullet-point summary strictly derived from the text without any filler.]";
  } else {
    formattedQuery += "\n\n[Instruction: Provide an authentic, evidence-grounded answer covering all relevant clinical and technical details strictly derived from the text.]";
  }

  const assistantMsgEl = document.createElement('div');
  try {
    const payloadHistory = (state.chatHistory || [])
      .filter(m => m && typeof m.content === 'string' && m.content.trim().length > 0)
      .slice(-4)
      .map(m => ({
        role: (m.role === 'user' ? 'user' : 'assistant'),
        content: m.content.trim()
      }));

    const payload = {
      question: formattedQuery,
      top_k: isLongOrMultiPart ? 8 : 5,
      conversation_history: payloadHistory
    };
    const subject = document.getElementById('chat-subject')?.value;
    const module = document.getElementById('chat-module')?.value;
    if (subject) payload.subject = subject;
    if (module) payload.module = module;
    if (state.activeDocId) {
      payload.document_ids = [state.activeDocId];
    }
    if (state.currentConversationId && state.currentConversationId !== 'null' && state.currentConversationId !== 'undefined') {
      payload.conversation_id = state.currentConversationId;
    }

    let streamedAnswer = "";
    let streamSucceeded = false;
    let streamCompleted = false;

    // Create assistant message bubble
    assistantMsgEl.className = 'flex items-start space-x-3 max-w-3xl';
    assistantMsgEl.innerHTML = `
      <div class="w-8 h-8 rounded-lg bg-[#18181B] text-amber-300 flex items-center justify-center flex-shrink-0 mt-0.5 shadow-xs">
        <i data-lucide="activity" class="w-4 h-4"></i>
      </div>
      <div class="bg-white border border-subtleborder rounded-2xl rounded-tl-sm p-4 shadow-xs space-y-2 flex-1 text-xs text-neutral-800">
        <div class="flex items-center justify-between border-b border-subtleborder/60 pb-1.5">
          <div class="flex items-center space-x-2">
            <span class="w-2 h-2 rounded-full bg-emerald-500"></span>
            <span class="font-mono-code font-bold text-neutral-900 text-[11px]">Perfusion AI</span>
            <span class="exam-marks-badge"></span>
          </div>
        </div>
        <div class="prose-clinical text-xs leading-relaxed text-neutral-800">
          <span class="inline-block w-2 h-3.5 bg-amber-500 animate-pulse"></span>
        </div>
      </div>
    `;

    const authHeaders = { 'Content-Type': 'application/json' };

    // Try streaming endpoint first for instant response
    let streamRes;
    try {
      streamRes = await apiFetch('/api/v1/chat/stream', {
        method: 'POST',
        headers: authHeaders,
        signal: request.signal,
        body: JSON.stringify(payload)
      });
      request.signal.throwIfAborted();

      if (streamRes.ok && streamRes.body) {
        clearTimeout(chatLoadingTimer);
        hideBackendLoading();
        typingIndicator.remove();
        chatMessages.appendChild(assistantMsgEl);
        if (window.lucide) lucide.createIcons();
        scrollChatToBottom();

        const proseDiv = assistantMsgEl.querySelector('.prose-clinical');
        const badgeEl = assistantMsgEl.querySelector('.exam-marks-badge');

        const reader = streamRes.body.getReader();
        const decoder = new TextDecoder();
        let buffer = '';

        const parseSseLine = (rawLine) => {
          const trimmed = rawLine.trim();
          if (!trimmed.startsWith('data:')) return;
          try {
            const eventData = JSON.parse(trimmed.slice(5).trim());
            if (eventData.type === 'meta') {
              if (eventData.conversation_id) {
                payload.conversation_id = eventData.conversation_id;
                state.currentConversationId = eventData.conversation_id;
                const storageKey = (state.user && state.user.sub) ? `perfusion_current_conv_id_${state.user.sub}` : 'perfusion_current_conv_id';
                localStorage.setItem(storageKey, eventData.conversation_id);
              }
              if (eventData.exam_marks && badgeEl) {
                badgeEl.className = 'text-[9px] font-mono-code bg-amber-100 text-amber-900 font-semibold px-2 py-0.5 rounded-full border border-amber-300 shadow-xs';
                badgeEl.textContent = `${eventData.exam_marks} MARKS`;
              }
            } else if (eventData.type === 'token') {
              streamedAnswer += eventData.content;
              proseDiv.innerHTML = renderMarkdownSafely(streamedAnswer, true);
              scrollChatToBottom();
            } else if (eventData.type === 'error') {
              const streamErr = new Error(eventData.error || 'Stream error from model');
              streamErr.isStreamError = true;
              throw streamErr;
            } else if (eventData.type === 'done') {
              streamCompleted = true;
              const evidenceDot = assistantMsgEl.querySelector('.bg-emerald-500');
              if (evidenceDot && eventData.grounded === false) {
                evidenceDot.classList.replace('bg-emerald-500', 'bg-amber-500');
              }
              state.currentCitations = Array.isArray(eventData.citations) ? eventData.citations : [];
              streamedAnswer = eventData.answer || streamedAnswer;
              if (streamedAnswer && streamedAnswer.trim()) {
                proseDiv.innerHTML = renderMarkdownSafely(streamedAnswer);
              }
              if (eventData.citations && Array.isArray(eventData.citations) && eventData.citations.length > 0) {
                state.currentCitations = eventData.citations;
                const bubble = assistantMsgEl.querySelector('.bg-white');
                if (bubble && !bubble.querySelector('[data-citation]')) {
                  const citContainer = document.createElement('div');
                  citContainer.innerHTML = renderCitationsHtml(eventData.citations);
                  bubble.appendChild(citContainer);
                }
              }
              if (window.lucide) lucide.createIcons();
              scrollChatToBottom();
              loadConversationsList();
            }
          } catch (e) {
            if (e && e.isStreamError) {
              throw e;
            }
          }
        };

        try {
          while (!streamCompleted) {
            const { done, value } = await reader.read();
            request.signal.throwIfAborted();
            if (done) break;

            buffer += decoder.decode(value, { stream: true });
            const lines = buffer.split(/\r?\n\r?\n/);
            buffer = lines.pop() || '';

            for (const line of lines) {
              parseSseLine(line);
              if (streamCompleted) break;
            }
          }
        } finally {
          reader.cancel().catch(() => {});
        }

        if (!streamCompleted && buffer.trim()) {
          const remainingLines = buffer.split(/\r?\n/);
          for (const line of remainingLines) {
            parseSseLine(line);
          }
        }

        if (streamCompleted && streamedAnswer.trim()) {
          state.chatHistory.push({ role: 'user', content: query });
          state.chatHistory.push({ role: 'assistant', content: streamedAnswer });
          streamSucceeded = true;
        } else if (streamedAnswer) {
          throw new Error('The reply was interrupted. Please try again.');
        }
      }
    } catch (streamErr) {
      request.signal.throwIfAborted();
      if (streamErr.isStreamError || streamedAnswer) throw streamErr;
      console.warn('Streaming encountered issue, falling back to /ask:', streamErr);
    }

    if (streamRes && streamRes.status >= 400 &&
        !(streamRes.status === 404 && !payload.conversation_id) && streamRes.status !== 405) {
      if (streamRes.status === 404 && payload.conversation_id) {
        state.currentConversationId = null;
        state.chatHistory = [];
        if (state.user?.sub) localStorage.removeItem(`perfusion_current_conv_id_${state.user.sub}`);
      }
      throw await chatResponseError(streamRes);
    }

    if (!streamSucceeded) {
      if (assistantMsgEl && assistantMsgEl.parentNode) {
        assistantMsgEl.remove();
      }
      if (!typingIndicator.parentNode) {
        chatMessages.appendChild(typingIndicator);
      }
      // Fallback to standard non-streaming /ask endpoint
      const response = await apiFetch('/api/v1/chat/ask', {
        method: 'POST',
        headers: authHeaders,
        signal: request.signal,
        body: JSON.stringify(payload)
      });
      request.signal.throwIfAborted();

      clearTimeout(chatLoadingTimer);
      hideBackendLoading();

      if (!response.ok) {
        throw await chatResponseError(response);
      }

      const data = await response.json();
      request.signal.throwIfAborted();
      if (typeof data.answer !== 'string' || !data.answer.trim()) {
        throw new Error('No answer was received. Please try again.');
      }
      if (data.conversation_id) {
        state.currentConversationId = data.conversation_id;
        const storageKey = (state.user && state.user.sub) ? `perfusion_current_conv_id_${state.user.sub}` : 'perfusion_current_conv_id';
        localStorage.setItem(storageKey, data.conversation_id);
        loadConversationsList();
      }
      typingIndicator.remove();
      if (data.citations && Array.isArray(data.citations)) {
        state.currentCitations = data.citations;
      }
      assistantMsgEl.innerHTML = `
        <div class="w-8 h-8 rounded-lg bg-[#18181B] text-amber-300 flex items-center justify-center flex-shrink-0 mt-0.5 shadow-xs">
          <i data-lucide="activity" class="w-4 h-4"></i>
        </div>
        <div class="bg-white border border-subtleborder rounded-2xl rounded-tl-sm p-4 shadow-xs space-y-2 flex-1 text-xs text-neutral-800">
          <div class="flex items-center justify-between border-b border-subtleborder/60 pb-1.5">
            <div class="flex items-center space-x-2">
              <span class="w-2 h-2 rounded-full ${data.grounded ? 'bg-emerald-500' : 'bg-amber-500'}"></span>
              <span class="font-mono-code font-bold text-neutral-900 text-[11px]">Perfusion AI</span>
              ${data.exam_marks ? `<span class="text-[9px] font-mono-code bg-amber-100 text-amber-900 font-semibold px-2 py-0.5 rounded-full border border-amber-300 shadow-xs">${data.exam_marks} MARKS</span>` : ''}
            </div>
          </div>
          <div class="prose-clinical text-xs leading-relaxed text-neutral-800">
            ${(data.answer && data.answer.trim()) ? renderMarkdownSafely(data.answer) : '<p class="text-neutral-500 italic">No response text received from the clinical model. Please try asking again.</p>'}
          </div>
          ${(data.citations && data.citations.length) ? renderCitationsHtml(data.citations) : ''}
        </div>
      `;
      chatMessages.appendChild(assistantMsgEl);
      if (window.lucide) lucide.createIcons();
      scrollChatToBottom();

      state.chatHistory.push({ role: 'user', content: query });
      state.chatHistory.push({ role: 'assistant', content: data.answer });
    }

  } catch (err) {
    if (activeChatRequest !== request) return;
    if (request.signal.aborted) err = request.signal.reason;
    hideBackendLoading();
    typingIndicator.remove();
    assistantMsgEl.remove();

    const rawMsg = (err && typeof err.message === 'string') ? err.message : extractErrorMessage(err);
    const displayMsg = (!rawMsg || rawMsg === '[object Object]')
      ? 'The cloud server encountered a temporary issue. Please re-send your question or start a fresh chat.'
      : rawMsg;

    const isNetworkOrColdStart = /failed to fetch|networkerror|load failed|network request failed|502|503|service unavailable/i.test(displayMsg);
    const errorBubble = document.createElement('div');
    errorBubble.className = 'flex items-start space-x-3 max-w-2xl';
    errorBubble.innerHTML = `
      <div class="w-8 h-8 rounded-lg ${isNetworkOrColdStart ? 'bg-amber-600' : 'bg-rose-600'} text-white flex items-center justify-center flex-shrink-0 mt-0.5 shadow-xs">
        <i data-lucide="${isNetworkOrColdStart ? 'server' : 'alert-circle'}" class="w-4 h-4"></i>
      </div>
      <div class="${isNetworkOrColdStart ? 'bg-amber-50 border border-amber-200 text-amber-950' : 'bg-rose-50 border border-rose-200 text-rose-900'} rounded-2xl rounded-tl-sm p-3.5 shadow-xs text-xs space-y-1">
        <p class="font-semibold">Unable to generate reply</p>
        <p class="font-mono-code text-[11px] leading-relaxed">
          ${escapeHtml(displayMsg)}
        </p>
      </div>
    `;
    chatMessages.appendChild(errorBubble);
  } finally {
    clearTimeout(requestTimeout);
    clearTimeout(chatLoadingTimer);
    if (activeChatRequest === request) {
      activeChatRequest = null;
      state.isChatSending = false;
      scrollChatToBottom();
      if (window.lucide) lucide.createIcons();
    }
  }
}

async function chatResponseError(response) {
  const body = await response.json().catch(() => ({}));
  const seconds = Number(response.headers.get('Retry-After'));
  if (response.status === 429 && Number.isInteger(seconds) && seconds > 0) {
    return new Error(`The chat request limit was reached. Try again in ${seconds} ${seconds === 1 ? 'second' : 'seconds'}.`);
  }
  return new Error(extractErrorMessage(body, `Server error: ${response.status}`));
}

async function clearChat(confirmFirst = true) {
  if (confirmFirst && state.chatHistory.length > 0) {
    const confirmed = await showConfirmDialog({
      title: 'Start New Conversation',
      message: 'Start a fresh conversation? Your past messages remain saved in Past Chats.',
      confirmText: 'Start New',
      danger: false
    });
    if (!confirmed) return;
  }
  conversationLoadSeq++;
  isConversationLoading = false;
  cancelChatRequest();
  state.chatHistory = [];
  state.currentCitations = [];
  state.activeDocId = null;
  state.activeDocName = null;
  state.currentConversationId = null;
  localStorage.removeItem('perfusion_current_conv_id');
  if (state.user && state.user.sub) {
    localStorage.removeItem(`perfusion_current_conv_id_${state.user.sub}`);
  }

  const sub = document.getElementById('chat-session-subtitle');
  if (sub) {
    sub.textContent = 'Evidence Grounded • 799-Page Textbook Active';
    sub.className = 'text-[11px] text-neutral-500 font-mono-code mt-0.5 truncate max-w-md';
  }

  const chatMessages = document.getElementById('chat-messages');
  if (chatMessages) {
    chatMessages.innerHTML = `
      <div class="flex items-start space-x-3 max-w-3xl">
        <div class="w-8 h-8 rounded-lg bg-[#18181B] text-amber-300 flex items-center justify-center flex-shrink-0 mt-0.5 shadow-xs">
          <i data-lucide="activity" class="w-4 h-4"></i>
        </div>
        <div class="bg-white border border-subtleborder rounded-2xl rounded-tl-sm p-5 shadow-xs space-y-3 flex-1 text-xs text-neutral-800">
          <div class="flex items-center justify-between border-b border-subtleborder/60 pb-2">
            <span class="font-mono-code font-bold text-neutral-900 text-[11px]">Perfusion AI Assistant</span>
          </div>
          <p class="leading-relaxed">
            Welcome to the clinical decision support chatroom. I am grounded directly in your uploaded Perfusion Technology curriculum and textbooks. You can ask detailed clinical questions, request procedure walk-throughs, or explore complex hemodynamics with full multi-turn follow-ups.
          </p>
          <div class="space-y-1.5 pt-1">
            <p class="text-[10px] font-mono-code uppercase tracking-wider text-neutral-400 font-semibold">Suggested Starters:</p>
            <div class="flex flex-wrap gap-1.5">
              <button onclick="sendSuggestedMessage('Walk me through the CPB circuit de-airing procedure and pre-bypass safety checks.')" class="bg-[#FAF8F5] hover:bg-[#F4E8D6] text-neutral-700 border border-subtleborder rounded-lg px-2.5 py-1 text-[11px] transition text-left">
                • Pre-bypass safety checks & de-airing
              </button>
              <button onclick="sendSuggestedMessage('What are the physiological causes and management of acute high arterial line pressure during CPB?')" class="bg-[#FAF8F5] hover:bg-[#F4E8D6] text-neutral-700 border border-subtleborder rounded-lg px-2.5 py-1 text-[11px] transition text-left">
                • Acute high arterial line pressure causes
              </button>
              <button onclick="sendSuggestedMessage('Compare alpha-stat vs pH-stat arterial blood gas management during deep hypothermic circulatory arrest.')" class="bg-[#FAF8F5] hover:bg-[#F4E8D6] text-neutral-700 border border-subtleborder rounded-lg px-2.5 py-1 text-[11px] transition text-left">
                • Alpha-stat vs pH-stat blood gas strategy
              </button>
            </div>
          </div>
        </div>
      </div>
    `;
    if (window.lucide) lucide.createIcons();
  }
  loadConversationsList();
}

// ==========================================
// 5. CITATION INSPECTOR DRAWER
// ==========================================
function renderCitationsHtml(citations) {
  if (!citations || !Array.isArray(citations) || citations.length === 0) return '';
  const pills = citations.map((c, i) => {
    const isWord = /\.docx$/i.test(c.source || '');
    const pageText = c.page ? `${isWord ? 'Section ' : 'P.'}${c.page}` : '';
    const src = (c.source || 'Curriculum Reference').replace(/\.(pdf|docx)$/i, '');
    const shortSrc = src.length > 24 ? src.slice(0, 22) + '…' : src;
    const citationData = escapeHtml(JSON.stringify(c));
    return `
      <button 
        type="button"
        data-citation="${citationData}"
        class="inline-flex items-center space-x-1.5 bg-neutral-50 hover:bg-neutral-100 active:scale-95 border border-subtleborder rounded-md px-2 py-1 text-[10px] text-neutral-700 font-mono-code transition cursor-pointer shadow-2xs"
        title="Inspect ${escapeHtml(c.source || '')} ${isWord ? 'section' : 'page'} ${c.page || 1}"
      >
        <i data-lucide="book-open" class="w-3 h-3 text-amber-700 flex-shrink-0"></i>
        <span class="truncate max-w-[130px] font-medium">[${i + 1}] ${escapeHtml(shortSrc)}</span>
        ${c.module ? `<span>${escapeHtml(c.module)}</span>` : ''}
        ${pageText ? `<span class="text-neutral-400 font-semibold">${escapeHtml(pageText)}</span>` : ''}
      </button>
    `;
  }).join('');

  return `
    <div class="mt-3 pt-2.5 border-t border-subtleborder/60">
      <div class="flex items-center space-x-1 text-[10px] text-neutral-500 font-mono-code mb-1.5 font-medium">
        <i data-lucide="shield-check" class="w-3 h-3 text-emerald-600"></i>
        <span>Evidence Grounded Citations (${citations.length}):</span>
      </div>
      <div class="flex flex-wrap gap-1.5">
        ${pills}
      </div>
    </div>
  `;
}
document.addEventListener('click', event => {
  const button = event.target.closest?.('button[data-citation]');
  if (button) showDirectCitation(JSON.parse(button.dataset.citation));
});
window.renderCitationsHtml = renderCitationsHtml;

function openCitationDrawer(index) {
  const citation = state.currentCitations[index];
  if (!citation) return;

  const drawer = document.getElementById('citation-drawer');
  const sourceEl = document.getElementById('drawer-source');
  const pageEl = document.getElementById('drawer-page');
  const excerptEl = document.getElementById('drawer-excerpt');

  if (sourceEl) sourceEl.textContent = citation.source;
  if (pageEl) pageEl.textContent = `${/\.docx$/i.test(citation.source || '') ? 'Document section' : 'PDF page'} ${citation.page || 1}`;
  if (excerptEl) excerptEl.textContent = `"${citation.excerpt}"`;

  closeMobileSidebar();
  closeConversationsDrawer();

  const backdrop = document.getElementById('conversations-backdrop');
  if (backdrop) backdrop.classList.remove('hidden');

  if (drawer) {
    drawer.classList.remove('translate-x-full');
  }
  if (window.lucide) lucide.createIcons();
}

function closeCitationDrawer() {
  const drawer = document.getElementById('citation-drawer');
  if (drawer) {
    drawer.classList.add('translate-x-full');
  }
  const convDrawer = document.getElementById('conversations-drawer');
  const isConvClosed = !convDrawer || convDrawer.classList.contains('translate-x-full');
  if (isConvClosed) {
    const backdrop = document.getElementById('conversations-backdrop');
    if (backdrop) backdrop.classList.add('hidden');
  }
}

// ==========================================
// 6. MULTIPLE-CHOICE QUESTIONS (EXAM ENGINE)
// ==========================================
async function generateMCQs() {
  const topicInput = document.getElementById('mcq-topic');
  const countSelect = document.getElementById('mcq-count');
  const container = document.getElementById('mcq-container');

  const topic = topicInput ? topicInput.value.trim() : 'Cardiopulmonary bypass physiology';
  const num_questions = countSelect ? parseInt(countSelect.value, 10) : 3;

  if (!topic) return;

  container.innerHTML = `
    <div class="bg-white border border-subtleborder rounded-xl p-8 text-center space-y-3 shadow-sm">
      <div class="inline-block animate-spin w-7 h-7 border-2 border-darktext border-t-transparent rounded-full"></div>
      <p class="text-sm font-medium text-neutral-800">Synthesizing ${num_questions} evidence-based MCQs on "${escapeHtml(topic)}"...</p>
      <p class="text-xs text-neutral-400 font-mono-code">Grounding questions in indexed textbook chapters</p>
    </div>
  `;

  try {
    const res = await apiFetch('/api/v1/study/mcq', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ topic, num_questions })
    });

    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(extractErrorMessage(err, `Server error: ${res.status}`));
    }

    const data = await res.json();
    if (!data.questions || data.questions.length === 0) {
      container.innerHTML = `
        <div class="bg-amber-50 border border-amber-200 text-amber-900 p-5 rounded-xl text-xs">
          <p class="font-semibold">Insufficient Evidence Found</p>
          <p class="mt-1">The knowledge base did not contain enough specific material on "${escapeHtml(topic)}" to construct reliable questions.</p>
        </div>
      `;
      return;
    }

    container.innerHTML = '';

    data.questions.forEach((q, qIndex) => {
      const card = document.createElement('div');
      card.className = 'bg-white border border-subtleborder rounded-xl p-6 shadow-sm space-y-4';
      
      let optionsHtml = '';
      q.options.forEach(opt => {
        optionsHtml += `
          <button 
            class="mcq-option w-full text-left p-3.5 rounded-lg border border-subtleborder hover:border-neutral-400 bg-neutral-50/50 hover:bg-neutral-100/50 transition flex items-start space-x-3 text-xs"
            data-key="${escapeHtml(opt.key)}"
          >
            <span class="font-mono-code font-bold w-5 h-5 rounded flex items-center justify-center bg-white border border-neutral-300 text-neutral-700 text-[11px] flex-shrink-0">${escapeHtml(opt.key)}</span>
            <span class="text-neutral-800 leading-snug pt-0.5">${escapeHtml(opt.text)}</span>
          </button>
        `;
      });

      card.innerHTML = `
        <div class="flex items-center justify-between border-b border-subtleborder pb-3">
          <span class="text-xs font-mono-code uppercase text-neutral-500 font-semibold">Question ${qIndex + 1} of ${data.questions.length}</span>
          <span class="text-[10px] font-mono-code bg-sandbadge text-neutral-800 px-2 py-0.5 rounded font-semibold">BOARD PREP</span>
        </div>
        
        <p class="text-sm font-semibold text-neutral-900 leading-relaxed">${escapeHtml(q.question)}</p>
        
        <div class="space-y-2">
          ${optionsHtml}
        </div>

        <div id="explanation-${qIndex}" class="hidden pt-3 border-t border-subtleborder text-xs space-y-2">
          <div class="flex items-center space-x-1.5 font-semibold text-emerald-800">
            <i data-lucide="check-circle" class="w-4 h-4 text-emerald-600"></i>
            <span>Correct Answer: Option ${escapeHtml(q.correct_answer)}</span>
          </div>
          <p class="text-neutral-700 leading-relaxed bg-[#FBF9F5] p-3 rounded-lg border border-subtleborder">${escapeHtml(q.explanation)}</p>
          ${(q.citations && q.citations.length) ? renderCitationsHtml(q.citations) : ''}
        </div>
      `;

      card.querySelectorAll('.mcq-option').forEach(button => {
        button.addEventListener('click', () => checkAnswer(button, button.dataset.key, q.correct_answer, 'explanation-' + qIndex));
      });
      container.appendChild(card);
    });

    if (window.lucide) lucide.createIcons();

  } catch (err) {
    container.innerHTML = `
      <div class="bg-rose-50 border border-rose-200 text-rose-800 p-4 rounded-xl text-xs">
        <p class="font-semibold">Failed to generate MCQs</p>
        <p class="font-mono-code mt-1">${escapeHtml(err.message)}</p>
      </div>
    `;
  }
}

function checkAnswer(btn, selectedKey, correctKey, explanationId) {
  const parent = btn.parentElement;
  const allButtons = parent.querySelectorAll('.mcq-option');
  
  // Disable further clicks
  allButtons.forEach(b => {
    b.disabled = true;
    b.classList.remove('hover:border-neutral-400', 'hover:bg-neutral-100/50');
    if (b.dataset.key === correctKey) {
      b.classList.add('bg-emerald-50', 'border-emerald-500', 'text-emerald-950');
      b.querySelector('span:first-child').classList.add('bg-emerald-600', 'text-white', 'border-emerald-600');
    }
  });

  if (selectedKey !== correctKey) {
    btn.classList.add('bg-rose-50', 'border-rose-400', 'text-rose-950');
    btn.querySelector('span:first-child').classList.add('bg-rose-600', 'text-white', 'border-rose-600');
  }

  const expEl = document.getElementById(explanationId);
  if (expEl) {
    expEl.classList.remove('hidden');
    if (window.lucide) lucide.createIcons();
  }
}

// ==========================================
// 7. KNOWLEDGE LIBRARY TABLE & REBUILD
// ==========================================
async function loadDocuments() {
  const tbody = document.getElementById('documents-table-body');
  const userId = state.user?.sub;
  if (!tbody || !userId) return;
  const fetchSeq = ++documentFetchSeq;

  tbody.innerHTML = `
    <tr>
      <td colspan="4" class="py-6 text-center text-neutral-400">
        <div class="inline-block animate-spin w-5 h-5 border-2 border-darktext border-t-transparent rounded-full mb-2"></div>
        <p>Loading indexed textbooks and documents...</p>
      </td>
    </tr>
  `;

  try {
    const res = await apiFetch('/api/v1/documents', {
      headers: getAuthHeaders()
    });
    if (!res.ok) throw new Error('Failed to fetch documents');
    const data = await res.json();
    if (fetchSeq !== documentFetchSeq || state.user?.sub !== userId) return;
    state.documents = data.documents || [];
    populateSourceFilters();

    if (state.documents.length === 0) {
      tbody.innerHTML = `
        <tr>
          <td colspan="4" class="py-6 text-center text-neutral-400">
            No curriculum reference documents loaded yet.
          </td>
        </tr>
      `;
      return true;
    }

    tbody.innerHTML = '';
    state.documents.forEach(doc => {
      const fileType = /\.docx$/i.test(doc.filename) ? 'DOCX' : 'PDF';
      const tr = document.createElement('tr');
      tr.className = 'library-document-row hover:bg-neutral-50/70 transition';
      tr.innerHTML = `
        <td class="py-3 px-4 font-medium text-neutral-900 flex items-center space-x-2">
          <i data-lucide="file-text" class="w-4 h-4 text-amber-700 flex-shrink-0"></i>
          <div class="min-w-0">
            <span class="block truncate max-w-56" title="${escapeHtml(doc.filename)}">${escapeHtml(doc.filename)}</span>
            <span class="inline-flex mt-1 rounded border border-subtleborder bg-neutral-50 px-1.5 py-0.5 text-[10px] font-semibold tracking-wide text-neutral-600">${fileType}</span>
            <span class="block text-[11px] text-neutral-500">${escapeHtml([doc.course, doc.semester, doc.subject, doc.module, doc.topic].filter(Boolean).join(' · '))}</span>
          </div>
        </td>
        <td class="py-3 px-4 font-mono-code text-neutral-600">${doc.total_pages || '—'} ${/\.docx$/i.test(doc.filename) ? 'sections' : 'pages'}</td>
        <td class="py-3 px-4">
          <span class="inline-flex items-center space-x-1.5 px-2 py-0.5 rounded-full text-[11px] font-medium bg-emerald-50 text-emerald-700 border border-emerald-200">
            <span class="w-1.5 h-1.5 rounded-full bg-emerald-500"></span>
            <span>Ready for chatbot</span>
          </span>
        </td>
        <td class="py-3 px-4 text-right">
          <div class="flex flex-wrap justify-end gap-x-3 gap-y-2 text-xs font-semibold text-amber-800">
            ${doc.preview_available ? `<button type="button" data-action="read">Read ${fileType}</button><button type="button" data-action="download">Download ${fileType}</button>` : ''}
            <button type="button" data-action="ask">Ask about this</button>
          </div>
        </td>
      `;
      tr.querySelector('[data-action="ask"]').addEventListener('click', () => {
        for (const id of ['chat-subject', 'chat-module']) {
          const filter = document.getElementById(id);
          if (filter) filter.value = '';
        }
        setQueryAndExecute('Summarize key principles in ' + doc.filename, doc.document_id, doc.filename);
      });
      tr.querySelector('[data-action="read"]')?.addEventListener('click', () => openLibraryDocument(doc));
      const download = tr.querySelector('[data-action="download"]');
      download?.addEventListener('click', async () => {
        download.disabled = true;
        try {
          const response = await apiFetch('/api/v1/documents/' + encodeURIComponent(doc.document_id) + '/download');
          if (!response.ok) throw new Error('Download unavailable');
          const url = URL.createObjectURL(await response.blob());
          const link = document.createElement('a');
          link.href = url;
          link.download = doc.filename;
          link.click();
          setTimeout(() => URL.revokeObjectURL(url), 30000);
        } catch {
          showToastNotification('Couldn’t download this document. Please try again.', 'error');
        } finally {
          download.disabled = false;
        }
      });
      tbody.appendChild(tr);
    });

    if (window.lucide) lucide.createIcons();
    return true;

  } catch (err) {
    if (fetchSeq !== documentFetchSeq || state.user?.sub !== userId) return;
    tbody.innerHTML = `
      <tr>
        <td colspan="4" class="py-6 text-center text-rose-600">
          Failed to load documents: ${escapeHtml(err.message)}
        </td>
      </tr>
    `;
  }
}

function openLibraryDocument(doc) {
  const dialog = document.getElementById('library-pdf-dialog');
  const title = document.getElementById('library-pdf-title');
  const label = document.getElementById('library-pdf-page');
  const image = document.getElementById('library-pdf-image');
  const wordText = document.getElementById('library-docx-text');
  const isWord = /\.docx$/i.test(doc.filename);
  const unit = isWord ? 'section' : 'page';
  const previous = document.getElementById('library-pdf-back');
  const next = document.getElementById('library-pdf-next');
  let page = 1;
  let url;
  const controller = new AbortController();
  title.textContent = doc.filename;
  dialog.addEventListener('close', () => {
    controller.abort();
    image.hidden = true;
    image.removeAttribute('src');
    wordText.hidden = true;
    wordText.textContent = '';
    if (url) URL.revokeObjectURL(url);
  }, { once: true });

  async function read(pageNumber) {
    previous.disabled = next.disabled = true;
    label.textContent = `Loading ${unit}…`;
    try {
      const response = await apiFetch('/api/v1/documents/' + encodeURIComponent(doc.document_id) + '/preview?page=' + pageNumber,
        { signal: controller.signal });
      if (!response.ok) throw new Error('Section unavailable');
      const content = isWord ? await response.text() : await response.blob();
      if (controller.signal.aborted) return;
      if (isWord) {
        wordText.textContent = content;
        wordText.hidden = false;
        image.hidden = true;
      } else {
        if (url) URL.revokeObjectURL(url);
        url = URL.createObjectURL(content);
        image.src = url;
        image.alt = 'Page ' + pageNumber;
        image.hidden = false;
        wordText.hidden = true;
      }
      page = pageNumber;
      label.textContent = `${isWord ? 'Section' : 'Page'} ${page} of ${doc.total_pages}`;
    } catch {
      if (!controller.signal.aborted) label.textContent = `Couldn’t load ${unit} ${pageNumber}.`;
    } finally {
      if (!controller.signal.aborted) {
        previous.disabled = page <= 1;
        next.disabled = page >= doc.total_pages;
      }
    }
  }

  previous.onclick = () => read(page - 1);
  next.onclick = () => read(page + 1);
  dialog.showModal();
  read(page);
}

function populateSourceFilters() {
  const filters = document.getElementById('chat-source-filters');
  if (!filters) return;
  let available = false;
  for (const key of ['subject', 'module']) {
    const select = document.getElementById('chat-' + key);
    const previous = select.value;
    const values = [...new Set(state.documents.filter(doc => doc.status === 'indexed').map(doc => doc[key]).filter(Boolean))].sort();
    select.replaceChildren(new Option(key === 'subject' ? 'All subjects' : 'All modules', ''));
    for (const value of values) select.add(new Option(value, value));
    if (values.includes(previous)) select.value = previous;
    available ||= values.length > 0;
  }
  filters.classList.toggle('hidden', !available);
}

async function refreshLibrary() {
  if (await loadDocuments()) showToastNotification('Clinical library refreshed', 'success');
}
window.rebuildIndex = refreshLibrary;

// ==========================================
// 9. CLINICAL CALCULATORS (PERFUSION SUITE)
// ==========================================
function calculateBSA() {
  const height = parseFloat(document.getElementById('calc-height')?.value || '175');
  const weight = parseFloat(document.getElementById('calc-weight')?.value || '75');

  if (height > 0 && weight > 0) {
    // Mosteller formula: sqrt((H * W) / 3600)
    const bsa = Math.sqrt((height * weight) / 3600);
    const bsaEl = document.getElementById('calc-bsa-result');
    if (bsaEl) bsaEl.textContent = bsa.toFixed(2) + ' m²';

    // Auto-sync into flow rate BSA input
    const flowBsaInput = document.getElementById('calc-flow-bsa');
    if (flowBsaInput) {
      flowBsaInput.value = bsa.toFixed(2);
      calculateFlowRate();
    }
  }
}

function calculateFlowRate() {
  const bsa = parseFloat(document.getElementById('calc-flow-bsa')?.value || '1.91');
  const ci = parseFloat(document.getElementById('calc-flow-ci')?.value || '2.4');

  if (bsa > 0 && ci > 0) {
    // Flow Rate = BSA * Cardiac Index
    const flowRate = bsa * ci;
    const flowRateMl = flowRate * 1000;

    const flowEl = document.getElementById('calc-flow-rate-result');
    const flowMlEl = document.getElementById('calc-flow-rate-ml');
    if (flowEl) flowEl.textContent = flowRate.toFixed(2) + ' L/min';
    if (flowMlEl) flowMlEl.textContent = Math.round(flowRateMl).toLocaleString() + ' mL/min';
  }
}

// Backward compatibility alias
function calculateBSAAndFlow() {
  calculateBSA();
  calculateFlowRate();
}

// ==========================================
// 10. GOOGLE AUTHENTICATION & USER PROFILE
// ==========================================

async function checkBrowserSession() {
  const user = state.user;
  if (!user || document.visibilityState === 'hidden') return;
  try {
    const response = await apiFetch('/api/v1/auth/me');
    if (response.status === 401 && state.user === user) {
      const renewed = await refreshBrowserSession();
      if (renewed.ok) {
        const restoredUser = await renewed.json();
        if (restoredUser.sub !== user.sub) setAuthenticatedUser(restoredUser);
        else {
          state.user = restoredUser;
          renderAuthUI();
        }
      } else if (renewed.status === 401 && state.user === user) {
        clearAuthenticatedUser();
        openLoginScreen();
      }
    }
  } catch (error) {
    console.debug('Session check unavailable', error);
  }
}

async function initAuth(oauthCallback = false) {
  if (!document.getElementById('auth-container')) return;
  const configPromise = fetchAuthConfig();

  try {
    let restoredFromOAuth = false;
    if (oauthCallback) {
      await configPromise;
      if (window.supabaseClient) {
        const { data } = await window.supabaseClient.auth.getSession();
        if (data?.session?.access_token) await syncSupabaseSession(data.session);
        if (state.user) {
          authCheckPending = false;
          restoredFromOAuth = true;
        }
      }
    }
    if (!restoredFromOAuth) {
      const me = await apiFetch('/api/v1/auth/me');
      if (me.ok) {
        authCheckPending = false;
        setAuthenticatedUser(await me.json());
      } else if (me.status === 401) {
        await configPromise;
        const renewed = await refreshBrowserSession();
        if (renewed.ok) {
          authCheckPending = false;
          setAuthenticatedUser(await renewed.json());
        } else if (renewed.status === 401) {
          if (window.supabaseClient) {
            const { data } = await window.supabaseClient.auth.getSession();
            if (data?.session?.access_token) await syncSupabaseSession(data.session);
          }
          authCheckPending = !authConfigLoaded && !state.user;
        }
      }
    }
  } catch (error) {
    console.debug('Session unavailable', error);
  }

  // Close user dropdown when clicking outside
  if (!authClickListenerInstalled) document.addEventListener('click', (e) => {
    const authContainer = document.getElementById('auth-container');
    const dropdown = document.getElementById('user-dropdown-menu');
    if (dropdown && !dropdown.classList.contains('hidden')) {
      if (authContainer && !authContainer.contains(e.target)) {
        dropdown.classList.add('hidden');
      }
    }
  });
  authClickListenerInstalled = true;
}

let authConfigLoaded = false;
let authConfigPromise = null;
let gsiPollTimer = null;
let gsiInitialized = false;

async function fetchAuthConfig(force = false) {
  if (!force && authConfigLoaded) return state.authConfig;
  if (authConfigPromise && !force) return authConfigPromise;
  authConfigPromise = (async () => {
    try {
      const res = await apiFetch('/api/v1/auth/config');
      if (res.ok) {
        state.authConfig = await res.json();
        authConfigLoaded = true;
        const maintenance = document.getElementById('maintenance-banner');
        if (maintenance) maintenance.hidden = !state.authConfig.maintenance;
        for (const link of document.querySelectorAll("[onclick*=register]")) {
          link.hidden = state.authConfig.registrations === false;
        }
        updateAuthModalConfigUI(false);
        initializeGoogleGSI();
        initSupabaseClient();
      }
    } catch (err) {
      console.debug('Failed to fetch auth configuration', err);
    } finally {
      authConfigPromise = null;
    }
    return state.authConfig;
  })();
  return authConfigPromise;
}

function initializeGoogleGSI() {
  if (!state.authConfig.enabled || !state.authConfig.google_client_id) {
    console.log('Institutional authentication not configured. Guest clinician access active.');
    return;
  }
  if (gsiInitialized) return;
  if (gsiPollTimer) clearInterval(gsiPollTimer);

  // Poll for Google Identity Services script availability
  gsiPollTimer = setInterval(() => {
    if (gsiInitialized) {
      clearInterval(gsiPollTimer);
      gsiPollTimer = null;
      return;
    }
    if (window.google && google.accounts && google.accounts.id) {
      clearInterval(gsiPollTimer);
      gsiPollTimer = null;
      gsiInitialized = true;
      try {
        google.accounts.id.initialize({
          client_id: state.authConfig.google_client_id,
          callback: handleGoogleCredentialResponse,
          auto_select: false,
          cancel_on_tap_outside: true,
        });

        // Render official Google button inside modal target if element exists
        const modalTarget = document.getElementById('g_id_signin_modal_target');
        if (modalTarget) {
          google.accounts.id.renderButton(modalTarget, {
            theme: 'outline',
            size: 'large',
            type: 'standard',
            text: 'signin_with',
            shape: 'pill',
            logo_alignment: 'left',
            width: 280
          });
        }
        console.log('Google Identity Services initialized successfully.');
      } catch (e) {
        gsiInitialized = false;
        console.warn('Google GSI initialization error:', e);
      }
    }
  }, 300);

  // Stop polling after 10 seconds
  setTimeout(() => {
    if (gsiPollTimer) {
      clearInterval(gsiPollTimer);
      gsiPollTimer = null;
    }
  }, 10000);
}

function initSupabaseClient() {
  if (!state.authConfig || !state.authConfig.supabase_url || !state.authConfig.supabase_anon_key) {
    return;
  }
  if (window.supabaseClient?.supabaseUrl === state.authConfig.supabase_url) return;
  if (window.supabase && typeof window.supabase.createClient === 'function') {
    try {
      // Only the single-use PKCE verifier needs to survive a redirect.
      const memory = new Map();
      const storage = {
        getItem: key => key.endsWith('-code-verifier') ? sessionStorage.getItem(key) : memory.get(key) ?? null,
        setItem: (key, value) => key.endsWith('-code-verifier') ? sessionStorage.setItem(key, value) : memory.set(key, value),
        removeItem: key => { memory.delete(key); sessionStorage.removeItem(key); }
      };
      const legacyKey = 'sb-' + new URL(state.authConfig.supabase_url).hostname.split('.')[0] + '-auth-token';
      localStorage.removeItem(legacyKey);
      window.supabaseClient = window.supabase.createClient(
        state.authConfig.supabase_url,
        state.authConfig.supabase_anon_key,
        { auth: { flowType: 'pkce', storage, persistSession: true, autoRefreshToken: false } }
      );
      console.log('Supabase client initialized successfully.');

      // Listen to auth state changes
      window.supabaseClient.auth.onAuthStateChange(async (event, session) => {
        if ((event === 'SIGNED_IN' || event === 'TOKEN_REFRESHED') && session?.access_token) {
          await syncSupabaseSession(session);
        }
      });
    } catch (e) {
      console.warn('Supabase client initialization note:', e);
    }
  }
}

let sessionSyncPromise = null;
let sessionSyncToken = null;
let lastSyncedAccessToken = null;

async function syncSupabaseSession(session) {
  if (!session?.access_token) return null;
  if (session.access_token === lastSyncedAccessToken && state.user) return state.user;
  if (sessionSyncPromise && sessionSyncToken === session.access_token) return sessionSyncPromise;
  sessionSyncToken = session.access_token;
  const sync = performSupabaseSessionSync(session).finally(() => {
    if (sessionSyncPromise === sync) {
      sessionSyncPromise = null;
      sessionSyncToken = null;
    }
  });
  sessionSyncPromise = sync;
  return sessionSyncPromise;
}

async function performSupabaseSessionSync(session) {
  showLoginLoading(
    "Signing in with Google...",
    "Synchronizing user profile and isolating your clinical workspace...",
    "Authorizing user session..."
  );
  try {
    const res = await apiFetch('/api/v1/auth/session', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ access_token: session.access_token, refresh_token: session.refresh_token })
    });
    if (res.ok) {
      const user = await res.json();
      lastSyncedAccessToken = session.access_token;
      authCheckPending = false;
      if (state.user?.sub === user.sub) {
        state.user = user;
        renderAuthUI();
      } else {
        setAuthenticatedUser(user);
      }
      showAuthNotification(`Signed in as ${user.name}`);
      // Clean up URL hash if returned from OAuth redirect
      if (window.location.hash && (window.location.hash.includes('access_token') || window.location.hash.includes('type='))) {
        window.history.replaceState(null, '', window.location.pathname);
      }
      return user;
    } else {
      const err = await res.json().catch(() => ({}));
      showToastNotification(extractErrorMessage(err, 'Sign-in could not be completed.'), 'error');
    }
  } catch (err) {
    console.error('Supabase session sync error:', err);
    showToastNotification('Network error during Google sign-in.', 'error');
  } finally {
    hideLoginLoading();
  }
  return null;
}

function updateAuthModalConfigUI(populateInputs = false) {
  const badge = document.getElementById('oauth-status-badge');
  const desc = document.getElementById('oauth-status-desc');
  const supaUrlInput = document.getElementById('input-supabase-url');
  const supaKeyInput = document.getElementById('input-supabase-key');

  if (populateInputs) {
    if (supaUrlInput && state.authConfig.supabase_url) {
      supaUrlInput.value = state.authConfig.supabase_url;
    }
    if (supaKeyInput && state.authConfig.supabase_anon_key) {
      supaKeyInput.value = state.authConfig.supabase_anon_key;
    }
  }

  if (state.authConfig.supabase_enabled) {
    if (badge) {
      badge.textContent = 'Supabase Active';
      badge.className = 'font-mono-code text-[10px] px-2 py-0.5 rounded-full font-semibold bg-emerald-100 text-emerald-800';
    }
    if (desc) {
      const shortUrl = state.authConfig.supabase_url.replace(/^https?:\/\//, '');
      desc.innerHTML = `Supabase authentication active (<code class="bg-white px-1 py-0.5 rounded text-neutral-800 font-mono-code border border-subtleborder">${escapeHtml(shortUrl)}</code>). Institutional accounts, session tokens, and password recovery are verified via Supabase.`;
    }
  } else {
    if (badge) {
      badge.textContent = 'Setup Required';
      badge.className = 'font-mono-code text-[10px] px-2 py-0.5 rounded-full font-semibold bg-amber-100 text-amber-800';
    }
    if (desc) {
      desc.innerHTML = `Enter your Supabase Project URL and Anon Key below or in <code class="bg-white px-1 py-0.5 rounded border border-subtleborder">.env</code> to activate institutional cloud authentication.`;
    }
  }
}

function toggleSetupGuide() {
  const guide = document.getElementById('google-setup-guide');
  if (guide) {
    guide.classList.toggle('hidden');
  }
}

async function saveSupabaseCredentials() {
  const urlInput = document.getElementById('input-supabase-url');
  const keyInput = document.getElementById('input-supabase-key');
  const saveBtn = document.getElementById('btn-save-google-creds');

  const supabaseUrl = urlInput ? urlInput.value.trim() : '';
  const supabaseKey = keyInput ? keyInput.value.trim() : '';

  if (!supabaseUrl || !supabaseKey) {
    showToastNotification('Please enter both Supabase Project URL and Anon Key.', 'error');
    return;
  }

  if (saveBtn) {
    saveBtn.disabled = true;
    saveBtn.innerHTML = '<i data-lucide="loader" class="w-3.5 h-3.5 animate-spin"></i><span>Connecting...</span>';
    if (window.lucide) lucide.createIcons();
  }

  try {
    const res = await apiFetch('/api/v1/auth/configure', {
      method: 'POST',
      headers: getAuthHeaders({ 'Content-Type': 'application/json' }),
      body: JSON.stringify({
        supabase_url: supabaseUrl,
        supabase_anon_key: supabaseKey
      })
    });

    if (res.ok) {
      state.authConfig = await res.json();
      const maintenance = document.getElementById('maintenance-banner');
      if (maintenance) maintenance.hidden = !state.authConfig.maintenance;
      for (const link of document.querySelectorAll("[onclick*=register]")) {
        link.hidden = state.authConfig.registrations === false;
      }
      updateAuthModalConfigUI();
      initSupabaseClient();
      showAuthNotification('Supabase Authentication configured and activated!');
      closeGoogleAuthModal();
    } else {
      const err = await res.json().catch(() => ({}));
      showToastNotification(`Activation failed: ${extractErrorMessage(err, 'Could not save credentials')}`, 'error');
    }
  } catch (err) {
    showToastNotification('Network error saving Supabase credentials', 'error');
  } finally {
    if (saveBtn) {
      saveBtn.disabled = false;
      saveBtn.innerHTML = '<i data-lucide="check" class="w-3.5 h-3.5"></i><span>Save & Activate Supabase</span>';
      if (window.lucide) lucide.createIcons();
    }
  }
}

async function startGoogleRedirect() {
  const bytes = crypto.getRandomValues(new Uint8Array(32));
  const base64url = bytes => btoa(String.fromCharCode(...bytes)).replaceAll('+', '-').replaceAll('/', '_').replace(/=+$/, '');
  const verifier = base64url(bytes);
  const digest = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(verifier));
  sessionStorage.setItem('google_verifier', verifier);
  const query = new URLSearchParams({ challenge: base64url(new Uint8Array(digest)), return_to: location.origin + location.pathname });
  const callback = state.authConfig.google_redirect_uri;
  const login = callback ? new URL('/api/v1/auth/google/login', callback).href : apiEndpoint('/api/v1/auth/google/login');
  location.assign(login + '?' + query);
}

async function finishGoogleRedirect() {
  const params = new URLSearchParams(location.hash.slice(1));
  if (!params.has('google_code') && !params.has('auth_error')) return;
  history.replaceState({}, '', location.pathname + location.search);
  const verifier = sessionStorage.getItem('google_verifier');
  sessionStorage.removeItem('google_verifier');
  try {
    if (!verifier || !params.has('google_code')) throw new Error();
    const response = await apiFetch('/api/v1/auth/google/exchange', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ code: params.get('google_code'), verifier })
    });
    if (!response.ok) throw new Error();
  } catch {
    showToastNotification('Google sign-in expired. Please sign in again.', 'error');
  }
}

async function initiateGoogleSignIn() {
  const btn = document.getElementById('btn-google-signin') || document.querySelector('button[onclick="initiateGoogleSignIn()"]');
  const originalHtml = btn ? btn.innerHTML : '';

  showLoginLoading(
    "Connecting to Google...",
    "Redirecting to Google account authentication...",
    "Opening Google sign-in..."
  );

  // 1. If Supabase is active, initiate Supabase Google OAuth
  if (window.supabaseClient && state.authConfig?.supabase_enabled) {
    try {
      if (btn) {
        btn.disabled = true;
        btn.innerHTML = '<span class="inline-block animate-spin w-3.5 h-3.5 border-2 border-stone-800 border-t-transparent rounded-full mr-2"></span><span>Redirecting to Google...</span>';
      }

      const { data, error } = await window.supabaseClient.auth.signInWithOAuth({
        provider: 'google',
        options: {
          redirectTo: window.location.origin + window.location.pathname
        }
      });

      if (error) {
        console.warn('Supabase Google OAuth error, falling back to direct OAuth:', error);
        // If Supabase Google provider is not yet enabled in Supabase dashboard, fall back seamlessly to backend Google OAuth
        if (state.authConfig?.google_client_id) {
          showLoginLoading(
            "Connecting to Google...",
            "Redirecting to Google OAuth authentication...",
            "Redirecting to Google..."
          );
          await startGoogleRedirect();
          return;
        }
        hideLoginLoading();
        showToastNotification(error.message || 'Google sign-in error with Supabase.', 'error');
        if (btn) {
          btn.disabled = false;
          btn.innerHTML = originalHtml;
        }
        return;
      }
      return;
    } catch (e) {
      console.warn('Supabase OAuth exception, falling back to direct OAuth:', e);
      if (state.authConfig?.google_client_id) {
        showLoginLoading(
          "Connecting to Google...",
          "Redirecting to Google OAuth authentication...",
          "Redirecting to Google..."
        );
        await startGoogleRedirect();
        return;
      }
      hideLoginLoading();
      if (btn) {
        btn.disabled = false;
        btn.innerHTML = originalHtml;
      }
    }
  }

  // 2. Direct Google OAuth (if client ID is configured)
  if (state.authConfig?.google_client_id) {
    showLoginLoading(
      "Connecting to Google...",
      "Redirecting to Google OAuth authentication...",
      "Redirecting to Google..."
    );
    await startGoogleRedirect();
    return;
  }

  hideLoginLoading();
  showToastNotification('Please configure Google OAuth credentials in Supabase or .env', 'info');
}

async function handleGoogleCredentialResponse(response) {
  if (!response || !response.credential) {
    console.error('Invalid credential received from Google');
    return;
  }

  showLoginLoading(
    "Signing in with Google...",
    "Verifying your Google credentials and isolating your clinical workspace...",
    "Validating Google ID token..."
  );

  try {
    const res = await apiFetch('/api/v1/auth/google', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ credential: response.credential })
    });

    if (res.ok) {
      const user = await res.json();
      setAuthenticatedUser(user);
      closeGoogleAuthModal();
      showAuthNotification(`Signed in as ${user.name}`);
    } else {
      const err = await res.json().catch(() => ({}));
      showToastNotification(`Sign-in failed: ${extractErrorMessage(err, 'Invalid Token')}`, 'error');
    }
  } catch (err) {
    console.error('Authentication network error:', err);
    showToastNotification('Failed to connect to authentication backend.', 'error');
  } finally {
    hideLoginLoading();
  }
}

// ==========================================
// DEDICATED FULL-VIEWPORT LOGIN SCREEN LOGIC
// ==========================================
function openLoginScreen() {
  const loginView = document.getElementById('view-login');
  const appShell = document.getElementById('app-shell');
  if (loginView) loginView.classList.remove('hidden');
  if (appShell) appShell.classList.add('hidden');
  document.documentElement.classList.remove('auth-pending');
  if (window.lucide) lucide.createIcons();
}

function bypassLoginToGuest() {
  const loginView = document.getElementById('view-login');
  const appShell = document.getElementById('app-shell');
  if (loginView) loginView.classList.add('hidden');
  if (appShell) appShell.classList.remove('hidden');
  document.documentElement.classList.remove('auth-pending');
  if (window.lucide) lucide.createIcons();
}

function toggleAuthBox(mode, event) {
  if (event) event.preventDefault();
  const boxLogin = document.getElementById('auth-box-login');
  const boxRegister = document.getElementById('auth-box-register');
  const codeInput = document.getElementById('reg-code');
  codeInput.value = '';
  delete codeInput.dataset.challenge;
  document.getElementById('reg-code-label').classList.add('hidden');
  if (mode === 'register') {
    if (boxLogin) boxLogin.classList.add('hidden');
    if (boxRegister) boxRegister.classList.remove('hidden');
  } else {
    if (boxRegister) boxRegister.classList.add('hidden');
    if (boxLogin) boxLogin.classList.remove('hidden');
  }
  if (window.lucide) lucide.createIcons();
}

function togglePasswordVisibility(inputId, iconId) {
  const input = document.getElementById(inputId);
  const icon = document.getElementById(iconId);
  if (!input || !icon) return;

  if (input.type === 'password') {
    input.type = 'text';
    icon.setAttribute('data-lucide', 'eye-off');
  } else {
    input.type = 'password';
    icon.setAttribute('data-lucide', 'eye');
  }
  if (window.lucide) lucide.createIcons();
}

async function handleForgotPassword(event) {
  if (event) event.preventDefault();
  const emailInput = document.getElementById('login-email');
  let email = emailInput ? emailInput.value.trim() : '';

  if (!email) {
    email = prompt('Enter your institutional email address for password recovery:');
    if (!email || !email.trim()) {
      return;
    }
    email = email.trim();
  }

  try {
    const res = await apiFetch('/api/v1/auth/recover-password', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ email })
    });

    const data = await res.json().catch(() => ({}));
    if (res.ok) {
      showToastNotification(data.message || `Password recovery instructions sent to ${email}`, 'info');
    } else {
      showToastNotification(extractErrorMessage(data, 'Could not initiate password recovery.'), 'error');
    }
  } catch (err) {
    showToastNotification('Network error contacting password recovery service.', 'error');
  }
}

async function handleEmailPasswordLogin(event) {
  if (event) event.preventDefault();
  const emailInput = document.getElementById('login-email');
  const passwordInput = document.getElementById('login-password');
  const rememberInput = document.getElementById('login-remember');
  const submitBtn = document.getElementById('btn-login-submit');

  const email = emailInput ? emailInput.value.trim() : '';
  const password = passwordInput ? passwordInput.value : '';
  const remember = rememberInput ? rememberInput.checked : true;

  if (!email || !password) {
    showToastNotification('Please enter both your institutional email and password.', 'error');
    return;
  }

  if (submitBtn) {
    submitBtn.disabled = true;
    submitBtn.innerHTML = '<span class="inline-block animate-spin w-3.5 h-3.5 border-2 border-white border-t-transparent rounded-full mr-2"></span><span>Signing in...</span>';
  }

  try {
    showLoginLoading(
      "Signing in...",
      "Authenticating institutional credentials & isolating your workspace...",
      "Verifying credentials..."
    );

    const res = await apiFetch('/api/v1/auth/login', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ email, password, remember_me: remember })
    });

    if (res.ok) {
      const user = await res.json();
      setAuthenticatedUser(user);
      showAuthNotification(`Welcome back, ${user.name}`);
    } else {
      const err = await res.json().catch(() => ({}));
      showToastNotification(extractErrorMessage(err, 'Incorrect institutional email or password.'), 'error');
    }
  } catch (err) {
    console.error('Email sign-in network error:', err);
    showToastNotification('Network error connecting to login server.', 'error');
  } finally {
    hideLoginLoading();
    if (submitBtn) {
      submitBtn.disabled = false;
      submitBtn.innerHTML = '<span>Sign in</span><i data-lucide="arrow-right" class="w-4 h-4"></i>';
      if (window.lucide) lucide.createIcons();
    }
  }
}

async function handleRegister(event) {
  if (event) event.preventDefault();
  const nameInput = document.getElementById('reg-name');
  const emailInput = document.getElementById('reg-email');
  const roleSelect = document.getElementById('reg-role');
  const passwordInput = document.getElementById('reg-password');
  const submitBtn = document.getElementById('btn-reg-submit');

  const name = nameInput ? nameInput.value.trim() : '';
  const email = emailInput ? emailInput.value.trim() : '';
  const role = roleSelect ? roleSelect.value : 'Clinical Perfusionist';
  const password = passwordInput ? passwordInput.value.trim() : '';

  if (!name || !email || !password) {
    showToastNotification('Please fill in all registration fields.', 'error');
    return;
  }

  if (submitBtn) {
    submitBtn.disabled = true;
    submitBtn.innerHTML = '<span class="inline-block animate-spin w-3.5 h-3.5 border-2 border-white border-t-transparent rounded-full mr-2"></span><span>Creating account...</span>';
  }

  try {
    showLoginLoading(
      "Creating account...",
      "Setting up your clinical perfusion workspace...",
      "Registering profile..."
    );

    const codeInput = document.getElementById('reg-code');
    const res = await apiFetch('/api/v1/auth/register', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name, email, role, password, challenge: codeInput.dataset.challenge || null, verification_code: codeInput.value || null })
    });

    if (res.ok) {
      const user = await res.json();
      if (user.status === 'verification_required') {
        hideLoginLoading();
        if (user.challenge) {
          codeInput.dataset.challenge = user.challenge;
          document.getElementById('reg-code-label').classList.remove('hidden');
          codeInput.focus();
        } else {
          toggleAuthBox('login');
        }
        showToastNotification(user.message, 'info');
        return;
      }
      codeInput.value = '';
      delete codeInput.dataset.challenge;
      document.getElementById('reg-code-label').classList.add('hidden');
      setAuthenticatedUser(user);
      showAuthNotification(`Account created! Welcome, ${user.name}`);
    } else {
      const err = await res.json().catch(() => ({}));
      showToastNotification(extractErrorMessage(err, 'Registration could not be completed.'), 'error');
    }
  } catch (err) {
    console.error('Registration network error:', err);
    showToastNotification('Network error connecting to registration server.', 'error');
  } finally {
    hideLoginLoading();
    if (submitBtn) {
      submitBtn.disabled = false;
      submitBtn.innerHTML = '<span>Create account</span><i data-lucide="arrow-right" class="w-4 h-4"></i>';
      if (window.lucide) lucide.createIcons();
    }
  }
}

function renderAuthUI() {
  const loggedOutDiv = document.getElementById('auth-logged-out');
  const loggedInDiv = document.getElementById('auth-logged-in');

  if (state.user && state.user.authenticated) {
    // Show logged-in profile
    if (loggedOutDiv) loggedOutDiv.classList.add('hidden');
    if (loggedInDiv) loggedInDiv.classList.remove('hidden');

    const nameEl = document.getElementById('user-display-name');
    const roleEl = document.getElementById('user-display-role');
    const dropdownName = document.getElementById('dropdown-user-name');
    const dropdownEmail = document.getElementById('dropdown-user-email');
    const avatarImg = document.getElementById('user-avatar-img');
    const avatarInitials = document.getElementById('user-avatar-initials');

    if (nameEl) nameEl.textContent = state.user.name || 'Clinician';
    if (roleEl) roleEl.textContent = state.user.role || 'Perfusionist';
    if (dropdownName) dropdownName.textContent = state.user.name || 'Clinician';
    if (dropdownEmail) dropdownEmail.textContent = state.user.email || '';

    if (state.user.picture && avatarImg) {
      avatarImg.src = state.user.picture;
      avatarImg.classList.remove('hidden');
      if (avatarInitials) avatarInitials.classList.add('hidden');
    } else if (avatarInitials) {
      const initial = (state.user.name || 'U').charAt(0).toUpperCase();
      avatarInitials.textContent = initial;
      avatarInitials.classList.remove('hidden');
      if (avatarImg) avatarImg.classList.add('hidden');
    }
  } else {
    // Show Sign-In button
    if (loggedOutDiv) loggedOutDiv.classList.remove('hidden');
    if (loggedInDiv) loggedInDiv.classList.add('hidden');
    const dropdown = document.getElementById('user-dropdown-menu');
    if (dropdown) dropdown.classList.add('hidden');
  }

  if (window.lucide) lucide.createIcons();
}

function toggleUserDropdown() {
  const dropdown = document.getElementById('user-dropdown-menu');
  if (dropdown) {
    dropdown.classList.toggle('hidden');
    if (window.lucide) lucide.createIcons();
  }
}

function openGoogleAuthModal() {
  const modal = document.getElementById('google-auth-modal');
  if (modal) {
    modal.classList.remove('hidden');
    modal.classList.add('flex');
    updateAuthModalConfigUI(true);
    if (window.lucide) lucide.createIcons();
  }
}

function closeGoogleAuthModal() {
  const modal = document.getElementById('google-auth-modal');
  if (modal) {
    modal.classList.add('hidden');
    modal.classList.remove('flex');
  }
}

async function handleSignOut() {
  showLoginLoading('Signing out...', 'Securing your session...', 'Ending your session...');
  try {
    const result = await apiFetch('/api/v1/auth/logout', { method: 'POST' });
    if (!result.ok) throw new Error('Sign-out failed. Please try again.');
  } catch (e) {
    hideLoginLoading();
    showToastNotification('Sign-out failed. Please try again.', 'error');
    return;
  }

  clearAuthenticatedUser();

  if (window.supabaseClient) {
    try {
      await window.supabaseClient.auth.signOut({ scope: 'local' });
    } catch (e) {
      console.debug('Supabase client signOut note:', e);
    }
  }

  if (window.google && google.accounts && google.accounts.id) {
    google.accounts.id.disableAutoSelect();
  }

  showAuthNotification('Signed out of session');
  openLoginScreen();
}

function showToastNotification(text, type = 'info') {
  const note = document.createElement('div');
  const dotColor = type === 'error' ? 'bg-rose-500' : (type === 'success' ? 'bg-emerald-400' : 'bg-amber-400');
  const borderColor = type === 'error' ? 'border-rose-800/80' : 'border-neutral-700';

  note.className = `fixed bottom-5 right-5 bg-darktext text-white text-xs font-medium px-4 py-2.5 rounded-xl shadow-2xl z-[70] flex items-center space-x-2.5 border ${borderColor} animate-in fade-in slide-in-from-bottom-2 duration-200`;
  note.innerHTML = `<span class="w-2 h-2 rounded-full ${dotColor} flex-shrink-0"></span><span class="leading-tight">${escapeHtml(text)}</span>`;
  document.body.appendChild(note);

  setTimeout(() => {
    note.classList.add('opacity-0', 'transition-opacity', 'duration-300');
    setTimeout(() => note.remove(), 350);
  }, 3200);
}

function showAuthNotification(text) {
  showToastNotification(text, 'success');
}

function showConfirmDialog({
  title = 'Delete Conversation',
  message = 'Are you sure you want to delete this chat session? This action cannot be undone.',
  confirmText = 'Delete',
  danger = true,
  loadingText = 'Deleting...',
  onConfirm = null
} = {}) {
  return new Promise((resolve, reject) => {
    let modal = document.getElementById('app-confirm-modal');
    if (!modal) {
      modal = document.createElement('div');
      modal.id = 'app-confirm-modal';
      modal.className = 'fixed inset-0 z-[80] flex items-center justify-center p-4 bg-black/45 backdrop-blur-[2px] transition-opacity duration-200';
      modal.innerHTML = `
        <div class="bg-white rounded-2xl max-w-sm w-full p-6 shadow-2xl border border-subtleborder space-y-4 transform transition-all duration-200">
          <div id="confirm-dialog-icon-wrap" class="w-11 h-11 rounded-full ${danger ? 'bg-rose-50 text-rose-600' : 'bg-amber-50 text-amber-700'} flex items-center justify-center mx-auto">
            <i data-lucide="${danger ? 'trash-2' : 'help-circle'}" class="w-5 h-5"></i>
          </div>
          <div class="text-center space-y-1.5">
            <h3 class="text-base font-editorial font-bold text-neutral-900" id="confirm-dialog-title">${escapeHtml(title)}</h3>
            <p class="text-xs text-neutral-500 leading-relaxed" id="confirm-dialog-message">${escapeHtml(message)}</p>
          </div>
          <div class="flex items-center space-x-2.5 pt-2">
            <button id="confirm-dialog-cancel" class="flex-1 py-2 px-3 border border-subtleborder hover:bg-neutral-100 rounded-xl text-xs font-semibold text-neutral-700 transition cursor-pointer">
              Cancel
            </button>
            <button id="confirm-dialog-btn" class="flex-1 py-2 px-3 ${danger ? 'bg-rose-600 hover:bg-rose-700' : 'bg-darktext hover:bg-neutral-800'} text-white rounded-xl text-xs font-semibold shadow-xs transition cursor-pointer flex items-center justify-center">
              ${escapeHtml(confirmText)}
            </button>
          </div>
        </div>
      `;
      document.body.appendChild(modal);
    } else {
      const iconWrap = document.getElementById('confirm-dialog-icon-wrap');
      const titleEl = document.getElementById('confirm-dialog-title');
      const msgEl = document.getElementById('confirm-dialog-message');
      const btn = document.getElementById('confirm-dialog-btn');
      const btnCancel = document.getElementById('confirm-dialog-cancel');
      if (iconWrap) {
        iconWrap.className = `w-11 h-11 rounded-full ${danger ? 'bg-rose-50 text-rose-600' : 'bg-amber-50 text-amber-700'} flex items-center justify-center mx-auto`;
        iconWrap.innerHTML = `<i data-lucide="${danger ? 'trash-2' : 'help-circle'}" class="w-5 h-5"></i>`;
      }
      if (titleEl) titleEl.textContent = title;
      if (msgEl) msgEl.textContent = message;
      if (btn) {
        btn.disabled = false;
        btn.textContent = confirmText;
        btn.className = `flex-1 py-2 px-3 ${danger ? 'bg-rose-600 hover:bg-rose-700' : 'bg-darktext hover:bg-neutral-800'} text-white rounded-xl text-xs font-semibold shadow-xs transition cursor-pointer flex items-center justify-center`;
      }
      if (btnCancel) {
        btnCancel.disabled = false;
      }
      modal.classList.remove('hidden');
    }

    if (window.lucide) lucide.createIcons();

    const btnCancel = document.getElementById('confirm-dialog-cancel');
    const btnConfirm = document.getElementById('confirm-dialog-btn');

    function onCancelClick() {
      modal.classList.add('hidden');
      cleanup();
      resolve(false);
    }

    async function onConfirmClick() {
      if (typeof onConfirm === 'function') {
        btnConfirm.disabled = true;
        btnCancel.disabled = true;
        btnConfirm.innerHTML = `
          <span class="inline-flex items-center space-x-1.5">
            <span class="inline-block animate-spin w-3 h-3 border-2 border-white border-t-transparent rounded-full"></span>
            <span>${escapeHtml(loadingText)}</span>
          </span>
        `;
        try {
          await onConfirm();
          modal.classList.add('hidden');
          cleanup();
          resolve(true);
        } catch (err) {
          btnConfirm.disabled = false;
          btnCancel.disabled = false;
          btnConfirm.textContent = confirmText;
          modal.classList.add('hidden');
          cleanup();
          reject(err);
        }
      } else {
        modal.classList.add('hidden');
        cleanup();
        resolve(true);
      }
    }

    function cleanup() {
      btnCancel.removeEventListener('click', onCancelClick);
      btnConfirm.removeEventListener('click', onConfirmClick);
    }

    btnCancel.addEventListener('click', onCancelClick);
    btnConfirm.addEventListener('click', onConfirmClick);
  });
}

// ==========================================
// 12. PAST CONVERSATIONS DRAWER
// ==========================================
function toggleConversationsDrawer() {
  closeMobileSidebar();
  closeCitationDrawer();
  const drawer = document.getElementById('conversations-drawer');
  const backdrop = document.getElementById('conversations-backdrop');
  if (!drawer) return;
  const isClosed = drawer.classList.contains('translate-x-full');
  if (isClosed) {
    drawer.classList.remove('translate-x-full');
    if (backdrop) backdrop.classList.remove('hidden');
    loadConversationsList();
  } else {
    drawer.classList.add('translate-x-full');
    if (backdrop) backdrop.classList.add('hidden');
  }
}

function closeConversationsDrawer() {
  const drawer = document.getElementById('conversations-drawer');
  const backdrop = document.getElementById('conversations-backdrop');
  if (drawer) drawer.classList.add('translate-x-full');
  if (backdrop) backdrop.classList.add('hidden');
}

async function loadConversationsList() {
  const container = document.getElementById('conversations-list-container');
  if (!container) return;

  const currentSeq = ++conversationFetchSeq;
  const currentSub = state.user ? state.user.sub : null;

  if (!state.user) {
    container.innerHTML = `
      <div class="py-8 text-center text-xs text-neutral-400 font-mono-code space-y-2">
        <i data-lucide="lock" class="w-6 h-6 mx-auto text-neutral-300"></i>
        <p class="font-medium text-neutral-600">Authentication Required</p>
        <p class="text-[10px] text-neutral-400">Sign in with Google to view and sync your private chat history.</p>
      </div>
    `;
    if (window.lucide) lucide.createIcons();
    return;
  }

  container.innerHTML = `
    <div class="py-6 text-center text-xs text-neutral-400 font-mono-code flex items-center justify-center space-x-2">
      <span class="w-2 h-2 rounded-full bg-amber-500 animate-pulse"></span>
      <span>Loading your conversations...</span>
    </div>
  `;

  try {
    const res = await apiFetch('/api/v1/conversations', {
      headers: getAuthHeaders()
    });

    if (currentSeq !== conversationFetchSeq || !state.user || state.user.sub !== currentSub) {
      return;
    }

    if (res.status === 401) {
      container.innerHTML = `
        <div class="py-8 text-center text-xs text-neutral-400 font-mono-code space-y-1">
          <i data-lucide="lock" class="w-6 h-6 mx-auto text-neutral-300"></i>
          <p>Session expired. Please sign in again.</p>
        </div>
      `;
      if (window.lucide) lucide.createIcons();
      return;
    }

    const data = await res.json();
    if (currentSeq !== conversationFetchSeq || !state.user || state.user.sub !== currentSub) {
      return;
    }

    if (data.status === 'database_not_configured') {
      container.innerHTML = `
        <div class="bg-amber-50 border border-amber-200/80 rounded-xl p-4 text-xs text-neutral-700 space-y-2">
          <div class="flex items-center space-x-2 font-semibold text-amber-900 font-mono-code text-[11px]">
            <i data-lucide="cloud-off" class="w-4 h-4 text-amber-700"></i>
            <span>Chat Cloud Sync</span>
          </div>
          <p class="leading-relaxed">
            Cloud session sync is currently offline. Your past conversations will appear here once connected.
          </p>
        </div>
      `;
      if (window.lucide) lucide.createIcons();
      return;
    }

    const convs = data.conversations || [];
    if (convs.length === 0) {
      container.innerHTML = `
        <div class="py-8 text-center text-xs text-neutral-400 font-mono-code space-y-1">
          <i data-lucide="message-square" class="w-6 h-6 mx-auto text-neutral-300"></i>
          <p>No past conversations yet.</p>
          <p class="text-[10px] text-neutral-400">Ask a question to start your first session.</p>
        </div>
      `;
      if (window.lucide) lucide.createIcons();
      return;
    }

    container.innerHTML = '';
    convs.forEach(c => {
      const el = document.createElement('div');
      el.id = `conv-card-${c.id}`;
      const isActive = state.currentConversationId === c.id;
      el.className = `p-3 rounded-xl border text-xs cursor-pointer transition flex items-start justify-between space-x-2 ${
        isActive
          ? 'bg-amber-50/90 border-amber-400 ring-1 ring-amber-300 shadow-xs'
          : 'bg-[#FAF8F5] border-subtleborder hover:bg-neutral-100/80'
      }`;
      // Make entire card clickable
      el.onclick = (e) => {
        if (e.target.closest('button')) return;
        loadConversationSession(c.id);
      };

      const dt = c.updated_at ? new Date(c.updated_at).toLocaleDateString([], { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' }) : '';
      el.innerHTML = `
        <div class="flex-1 space-y-1 min-w-0">
          <div class="flex items-center space-x-2">
            <p class="font-medium text-neutral-900 truncate flex-1">${escapeHtml(c.title || 'Untitled Session')}</p>
            ${isActive ? '<span class="text-[9px] font-mono-code font-bold uppercase bg-amber-200 text-amber-900 px-1.5 py-0.2 rounded flex-shrink-0">Active</span>' : ''}
          </div>
          <div class="flex items-center space-x-2 text-[10px] text-neutral-400 font-mono-code">
            <span>${dt}</span>
            <span>•</span>
            <span>${escapeHtml(c.message_count || 0)} msgs</span>
          </div>
        </div>
        <button type="button" class="text-neutral-400 hover:text-rose-600 p-1 rounded transition cursor-pointer flex-shrink-0" title="Delete chat">
          <i data-lucide="trash-2" class="w-3.5 h-3.5"></i>
        </button>
      `;
      const removeButton = el.querySelector('button');
      removeButton.id = 'conv-del-btn-' + c.id;
      removeButton.addEventListener('click', event => deleteConversationSession(c.id, event));
      container.appendChild(el);
    });

    if (window.lucide) lucide.createIcons();
  } catch (err) {
    if (currentSeq !== conversationFetchSeq) return;
    container.innerHTML = `
      <div class="p-3 text-xs text-rose-600 font-mono-code">
        Error loading conversations: ${escapeHtml(err.message)}
      </div>
    `;
  }
}

function showDirectCitation(citation) {
  if (!citation) return;
  const drawer = document.getElementById('citation-drawer');
  const sourceEl = document.getElementById('drawer-source');
  const pageEl = document.getElementById('drawer-page');
  const excerptEl = document.getElementById('drawer-excerpt');

  if (sourceEl) sourceEl.textContent = citation.source || 'Medical Document';
  if (pageEl) pageEl.textContent = `${/\.docx$/i.test(citation.source || '') ? 'Document section' : 'PDF page'} ${citation.page || 1}`;
  if (excerptEl) excerptEl.textContent = `"${citation.excerpt || citation.text || 'Excerpt not available'}"`;

  closeMobileSidebar();
  closeConversationsDrawer();

  const backdrop = document.getElementById('conversations-backdrop');
  if (backdrop) backdrop.classList.remove('hidden');

  if (drawer) {
    drawer.classList.remove('translate-x-full');
  }
  if (window.lucide) lucide.createIcons();
}
window.showDirectCitation = showDirectCitation;

async function loadConversationSession(convId, autoClose = true, autoSwitch = true) {
  const loadSeq = ++conversationLoadSeq;
  isConversationLoading = true;
  try {
    if (autoSwitch) {
      switchView('chat');
    }
    if (autoClose) {
      closeConversationsDrawer();
    }

    const chatMessages = document.getElementById('chat-messages');
    const res = await apiFetch(`/api/v1/conversations/${convId}`, {
      headers: getAuthHeaders(),
      signal: AbortSignal.timeout(60000)
    });
    if (loadSeq !== conversationLoadSeq) return;
    if (res.status === 401 || res.status === 403 || res.status === 404) {
      if (state.currentConversationId === convId) {
        clearChat(false);
      }
      if (res.status === 403) {
        showToastNotification('You do not have permission to access this conversation.', 'error');
      } else if (res.status === 401) {
        showToastNotification('Please sign in to access your saved conversations.', 'error');
      } else if (autoSwitch) {
        showToastNotification('This conversation is no longer available.', 'error');
      }
      return;
    }
    if (!res.ok) throw new Error('Unable to retrieve conversation.');
    const conv = await res.json();
    if (loadSeq !== conversationLoadSeq) return;

    cancelChatRequest();
    state.currentConversationId = conv.id;
    const storageKey = (state.user && state.user.sub) ? `perfusion_current_conv_id_${state.user.sub}` : 'perfusion_current_conv_id';
    localStorage.setItem(storageKey, conv.id);
    state.chatHistory = [];
    state.currentCitations = [];

    const sub = document.getElementById('chat-session-subtitle');
    if (sub && conv.title) {
      sub.textContent = `Session: "${conv.title}"`;
      sub.className = 'text-[11px] text-amber-900 font-mono-code mt-0.5 truncate max-w-md font-semibold';
    }

    if (!chatMessages) return;
    chatMessages.innerHTML = '';

    const messages = conv.messages || [];
    if (messages.length === 0) {
      chatMessages.innerHTML = `
        <div class="py-12 text-center text-xs text-neutral-400 font-mono-code space-y-2">
          <i data-lucide="message-square" class="w-8 h-8 mx-auto text-neutral-300"></i>
          <p class="font-medium text-neutral-600">This conversation session has no stored messages.</p>
          <p class="text-[11px] text-neutral-400">Ask a question below to begin this thread.</p>
        </div>
      `;
    } else {
      messages.forEach((m) => {
        state.chatHistory.push({ role: m.role, content: m.content });
        if (m.role === 'user') {
          const userEl = document.createElement('div');
          userEl.className = 'flex justify-end';
          userEl.innerHTML = `
            <div class="bg-[#18181B] text-white rounded-2xl rounded-tr-sm px-4 py-3 text-xs max-w-xl leading-relaxed shadow-xs space-y-1">
              <div class="flex items-center justify-between text-[10px] text-neutral-400 font-mono-code mb-1">
                <span>You</span>
              </div>
              <p class="whitespace-pre-wrap">${escapeHtml(m.content || '')}</p>
            </div>
          `;
          chatMessages.appendChild(userEl);
        } else {
          const asstEl = document.createElement('div');
          asstEl.className = 'flex items-start space-x-3 max-w-3xl';

          let parsedContent = renderMarkdownSafely(m.content || '');

          asstEl.innerHTML = `
            <div class="w-8 h-8 rounded-lg bg-[#18181B] text-amber-300 flex items-center justify-center flex-shrink-0 mt-0.5 shadow-xs">
              <i data-lucide="activity" class="w-4 h-4"></i>
            </div>
            <div class="bg-white border border-subtleborder rounded-2xl rounded-tl-sm p-4 shadow-xs space-y-2 flex-1 text-xs text-neutral-800">
              <div class="flex items-center justify-between border-b border-subtleborder/60 pb-1.5">
                <div class="flex items-center space-x-2">
                  <span class="w-2 h-2 rounded-full ${m.grounded !== false ? 'bg-emerald-500' : 'bg-amber-500'}"></span>
                  <span class="font-mono-code font-bold text-neutral-900 text-[11px]">Perfusion AI</span>
                </div>
              </div>
              <div class="prose-clinical text-xs leading-relaxed text-neutral-800">
                ${parsedContent}
              </div>
              ${(m.citations && m.citations.length) ? renderCitationsHtml(m.citations) : ''}
            </div>
          `;

          chatMessages.appendChild(asstEl);
        }
      });
    }

    loadConversationsList();
    scrollChatToBottom();
    if (window.lucide) lucide.createIcons();
  } catch (err) {
    if (loadSeq !== conversationLoadSeq) return;
    console.error('Failed to load conversation:', err);
    showToastNotification(`Could not load chat: ${err.message}`, 'error');
  } finally {
    if (loadSeq === conversationLoadSeq) isConversationLoading = false;
  }
}

async function deleteConversationSession(convId, event) {
  if (event) event.stopPropagation();
  const card = document.getElementById(`conv-card-${convId}`);
  const delBtn = document.getElementById(`conv-del-btn-${convId}`);

  try {
    const confirmed = await showConfirmDialog({
      title: 'Delete Chat Session',
      message: 'Are you sure you want to delete this conversation? This action cannot be undone.',
      confirmText: 'Delete',
      danger: true,
      loadingText: 'Deleting...',
      onConfirm: async () => {
        // Show loading state immediately on card
        if (card) {
          card.classList.add('opacity-40', 'pointer-events-none', 'bg-rose-50/50');
        }
        if (delBtn) {
          delBtn.innerHTML = '<div class="inline-block animate-spin w-3.5 h-3.5 border-2 border-rose-600 border-t-transparent rounded-full"></div>';
        }

        const res = await apiFetch(`/api/v1/conversations/${convId}`, {
          method: 'DELETE',
          headers: getAuthHeaders()
        });
        if (res.status === 403) {
          throw new Error('Unauthorized: You do not own this conversation.');
        }
        if (res.status === 401) {
          throw new Error('Please sign in to delete conversations.');
        }
        if (!res.ok) throw new Error('Delete failed on server.');

        if (state.currentConversationId === convId) {
          clearChat(false);
        }
      }
    });

    if (!confirmed) return;

    // Smoothly animate card removal
    if (card) {
      card.style.transition = 'all 0.22s ease-out';
      card.style.transform = 'translateX(18px)';
      card.style.opacity = '0';
      setTimeout(() => {
        loadConversationsList();
      }, 220);
    } else {
      loadConversationsList();
    }
    showToastNotification('Conversation deleted successfully', 'success');
  } catch (err) {
    if (card) {
      card.classList.remove('opacity-40', 'pointer-events-none', 'bg-rose-50/50');
    }
    if (delBtn) {
      delBtn.innerHTML = '<i data-lucide="trash-2" class="w-3.5 h-3.5"></i>';
      if (window.lucide) lucide.createIcons();
    }
    showToastNotification(`Delete failed: ${err.message}`, 'error');
  }
}

function startFreshChatFromDrawer() {
  switchView('chat');
  closeConversationsDrawer();
  clearChat(false);
}

// ==========================================
// PROGRESSIVE WEB APP (PWA) CONTROLLER
// ==========================================
let deferredInstallPrompt = null;

function registerServiceWorker() {
  if ('serviceWorker' in navigator && (window.location.protocol === 'https:' || window.location.hostname === 'localhost' || window.location.hostname === '127.0.0.1')) {
    window.addEventListener('load', () => {
      const swPath = window.location.pathname.startsWith('/app') ? '/app/sw.js' : '/sw.js';
      const swScope = window.location.pathname.startsWith('/app') ? '/app/' : '/';
      navigator.serviceWorker.register(swPath, { scope: swScope })
        .then((reg) => {
          console.log('[PWA] Service Worker registered successfully with scope:', reg.scope);
          reg.onupdatefound = () => {
            const installing = reg.installing;
            if (installing) {
              installing.onstatechange = () => {
                if (installing.state === 'installed' && navigator.serviceWorker.controller) {
                  console.log('[PWA] New version ready.');
                }
              };
            }
          };
        })
        .catch((err) => {
          console.debug('[PWA] Service Worker registration note:', err);
        });
    });
  }
}

function isAppInstalled() {
  return window.matchMedia('(display-mode: standalone)').matches ||
         window.matchMedia('(display-mode: fullscreen)').matches ||
         window.matchMedia('(display-mode: minimal-ui)').matches ||
         window.navigator.standalone === true ||
         document.referrer.includes('android-app://') ||
         localStorage.getItem('perfusion_pwa_installed') === 'true';
}

function isIosSafari() {
  const userAgent = window.navigator.userAgent.toLowerCase();
  const isIos = /iphone|ipad|ipod/.test(userAgent) && !window.MSStream;
  const isSafari = userAgent.includes('safari') && !userAgent.includes('chrome') && !userAgent.includes('crios') && !userAgent.includes('android');
  return isIos && isSafari;
}

function shouldShowInstallPrompt() {
  if (isAppInstalled()) return false;
  const dismissed = localStorage.getItem('perfusion_pwa_dismissed');
  if (dismissed) {
    const daysPassed = (Date.now() - parseInt(dismissed, 10)) / (1000 * 60 * 60 * 24);
    if (daysPassed < 14) return false;
  }
  return true;
}

function showPwaInstallModal(isIosMode = false) {
  if (isAppInstalled()) return;
  const modal = document.getElementById('pwa-install-modal');
  const iosInstructions = document.getElementById('pwa-ios-instructions');
  const installBtn = document.getElementById('btn-pwa-install-action');
  if (!modal) return;

  if (isIosMode) {
    if (iosInstructions) iosInstructions.classList.remove('hidden');
    if (installBtn) installBtn.classList.add('hidden');
  } else {
    if (iosInstructions) iosInstructions.classList.add('hidden');
    if (installBtn) installBtn.classList.remove('hidden');
  }

  modal.classList.remove('hidden');
  void modal.offsetWidth; // Force CSS reflow
  modal.classList.remove('translate-y-4', 'opacity-0');
  modal.classList.add('translate-y-0', 'opacity-100');
  if (window.lucide) lucide.createIcons();
}

function dismissPwaInstall() {
  const modal = document.getElementById('pwa-install-modal');
  localStorage.setItem('perfusion_pwa_dismissed', Date.now().toString());
  if (modal) {
    modal.classList.remove('translate-y-0', 'opacity-100');
    modal.classList.add('translate-y-4', 'opacity-0');
    setTimeout(() => {
      modal.classList.add('hidden');
    }, 300);
  }
}

async function triggerPwaInstall() {
  if (deferredInstallPrompt) {
    try {
      deferredInstallPrompt.prompt();
      const { outcome } = await deferredInstallPrompt.userChoice;
      if (outcome === 'accepted') {
        localStorage.setItem('perfusion_pwa_installed', 'true');
        dismissPwaInstall();
      }
      deferredInstallPrompt = null;
    } catch (err) {
      console.debug('[PWA] Prompt outcome error:', err);
    }
  } else if (isIosSafari()) {
    showPwaInstallModal(true);
  } else {
    showToastNotification('To install, open browser settings/menu and select "Install Perfusion AI" or "Add to Home Screen".', 'info');
  }
}

function updateInstallButtonsVisibility() {
  const headerBtn = document.getElementById('btn-header-install');
  const dropdownItem = document.getElementById('dropdown-install-item');
  const installed = isAppInstalled();

  if (installed) {
    if (headerBtn) headerBtn.classList.add('hidden');
    if (dropdownItem) dropdownItem.classList.add('hidden');
    const modal = document.getElementById('pwa-install-modal');
    if (modal) modal.classList.add('hidden');
    return;
  }

  // If install is available or on iOS Safari, surface install buttons
  if (deferredInstallPrompt || isIosSafari()) {
    if (headerBtn) {
      headerBtn.classList.remove('hidden');
      headerBtn.classList.add('inline-flex');
    }
    if (dropdownItem) {
      dropdownItem.classList.remove('hidden');
      dropdownItem.classList.add('flex');
    }
    if (window.lucide) lucide.createIcons();
  }
}

function initPwaInstallFlow() {
  updateInstallButtonsVisibility();

  // Listen for display mode changes (e.g. user opens in standalone mode)
  window.matchMedia('(display-mode: standalone)').addEventListener('change', () => {
    updateInstallButtonsVisibility();
  });

  // Capture beforeinstallprompt on supported browsers (Chrome, Edge, Samsung Internet, Android, Opera)
  window.addEventListener('beforeinstallprompt', (e) => {
    e.preventDefault();
    deferredInstallPrompt = e;
    updateInstallButtonsVisibility();

    if (shouldShowInstallPrompt()) {
      setTimeout(() => {
        showPwaInstallModal(false);
      }, 1600);
    }
  });

  // Listen for completed installation
  window.addEventListener('appinstalled', () => {
    deferredInstallPrompt = null;
    localStorage.setItem('perfusion_pwa_installed', 'true');
    dismissPwaInstall();
    updateInstallButtonsVisibility();
    showAuthNotification('Perfusion AI installed successfully!');
  });

  // iOS Safari flow (beforeinstallprompt is not supported)
  if (isIosSafari() && !isAppInstalled() && shouldShowInstallPrompt()) {
    setTimeout(() => {
      showPwaInstallModal(true);
    }, 2400);
  }
}

window.triggerPwaInstall = triggerPwaInstall;
window.dismissPwaInstall = dismissPwaInstall;

// ==========================================
// 14. MOBILE PWA & TOUCH ENHANCEMENTS
// ==========================================
function setupVisualViewportSync() {
  if (!window.visualViewport) {
    const onResize = () => {
      document.documentElement.style.setProperty('--app-height', `${window.innerHeight}px`);
    };
    window.addEventListener('resize', onResize);
    onResize();
    return;
  }

  const onViewportChange = () => {
    const vh = window.visualViewport.height;
    document.documentElement.style.setProperty('--app-height', `${vh}px`);

    // Detect virtual keyboard on mobile screens (viewport height shrinks notably)
    const isKeyboardOpen = (window.innerHeight - vh) > 140;
    if (isKeyboardOpen && window.innerWidth < 768) {
      document.body.classList.add('keyboard-open');
      const chatMessages = document.getElementById('chat-messages');
      if (chatMessages && state.activeView === 'chat') {
        chatMessages.scrollTop = chatMessages.scrollHeight;
      }
    } else if (!isKeyboardOpen && !document.activeElement?.matches('input, textarea')) {
      document.body.classList.remove('keyboard-open');
    }
  };

  window.visualViewport.addEventListener('resize', onViewportChange);
  window.visualViewport.addEventListener('scroll', onViewportChange);
  onViewportChange();
}

function setupMobileKeyboardHandling() {
  const chatInput = document.getElementById('chat-input');
  if (!chatInput) return;

  chatInput.addEventListener('focus', () => {
    if (window.innerWidth < 768) {
      document.body.classList.add('keyboard-open');
      setTimeout(() => {
        const chatMessages = document.getElementById('chat-messages');
        if (chatMessages) chatMessages.scrollTop = chatMessages.scrollHeight;
      }, 120);
    }
  });

  chatInput.addEventListener('blur', () => {
    setTimeout(() => {
      if (!document.activeElement?.matches('#chat-input, input, textarea')) {
        document.body.classList.remove('keyboard-open');
      }
    }, 150);
  });
}

function setupMobileSwipeGestures() {
  let touchStartX = 0;
  let touchStartY = 0;
  let touchEndX = 0;
  let touchEndY = 0;

  document.addEventListener('touchstart', (e) => {
    if (!e.changedTouches || e.changedTouches.length === 0) return;
    touchStartX = e.changedTouches[0].screenX;
    touchStartY = e.changedTouches[0].screenY;
  }, { passive: true });

  document.addEventListener('touchend', (e) => {
    if (!e.changedTouches || e.changedTouches.length === 0) return;
    touchEndX = e.changedTouches[0].screenX;
    touchEndY = e.changedTouches[0].screenY;
    handleSwipe();
  }, { passive: true });

  function handleSwipe() {
    const dx = touchEndX - touchStartX;
    const dy = touchEndY - touchStartY;

    // Only respond to predominantly horizontal swipes (avoid interfering with vertical scroll)
    if (Math.abs(dx) < 65 || Math.abs(dy) > Math.abs(dx) * 0.75) return;

    const sidebar = document.getElementById('app-sidebar');
    const isSidebarOpen = sidebar && !sidebar.classList.contains('-translate-x-full');
    const convDrawer = document.getElementById('conversations-drawer');
    const isConvOpen = convDrawer && !convDrawer.classList.contains('translate-x-full');
    const citDrawer = document.getElementById('citation-drawer');
    const isCitOpen = citDrawer && !citDrawer.classList.contains('translate-x-full');

    // Swipe Left (dx < -65)
    if (dx < 0) {
      if (isSidebarOpen) {
        closeMobileSidebar();
      } else if (touchStartX > (window.innerWidth - 50) && state.activeView === 'chat' && !isConvOpen && !isCitOpen) {
        toggleConversationsDrawer();
      }
    }
    // Swipe Right (dx > 65)
    else {
      if (isConvOpen) {
        closeConversationsDrawer();
      } else if (isCitOpen) {
        closeCitationDrawer();
      } else if (touchStartX < 40 && !isSidebarOpen) {
        toggleMobileSidebar();
      }
    }
  }
}


