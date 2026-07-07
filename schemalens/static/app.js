const state = {
  history: [],
  busy: false,
  health: null,
  activeRequest: null,
  databaseScope: '',
  databaseLabel: 'All Databases',
};

const elements = {
  conversation: document.querySelector('#conversation'),
  welcome: document.querySelector('#welcomeCard'),
  form: document.querySelector('#chatForm'),
  input: document.querySelector('#messageInput'),
  send: document.querySelector('#sendButton'),
  stop: document.querySelector('#stopButton'),
  newThread: document.querySelector('#newThread'),
  menuToggle: document.querySelector('#menuToggle'),
  rail: document.querySelector('#rail'),
  video: document.querySelector('#brandVideo'),
  databaseScope: document.querySelector('#databaseScope'),
  scopeNote: document.querySelector('#scopeNote'),
  activeDatabaseLabel: document.querySelector('#activeDatabaseLabel'),
};

function escapeHtml(value) {
  return String(value)
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&#039;');
}

function renderMarkdown(value) {
  const escaped = escapeHtml(value);
  const codeBlocks = [];
  let output = escaped.replace(/```(?:\w+)?\n?([\s\S]*?)```/g, (_, code) => {
    const index = codeBlocks.push(`<pre><code>${code.trim()}</code></pre>`) - 1;
    return `@@CODEBLOCK_${index}@@`;
  });
  output = output
    .replace(/`([^`]+)`/g, '<code>$1</code>')
    .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
    .replace(/^### (.+)$/gm, '<h4>$1</h4>')
    .replace(/^## (.+)$/gm, '<h3>$1</h3>')
    .replace(/^[-*] (.+)$/gm, '<li>$1</li>');
  output = output.replace(/(?:<li>.*<\/li>\n?)+/g, match => `<ul>${match}</ul>`);
  output = output
    .split(/\n{2,}/)
    .map(block => block.startsWith('<pre>') || block.startsWith('<ul>') || block.startsWith('<h') ? block : `<p>${block.replaceAll('\n', '<br>')}</p>`)
    .join('');
  codeBlocks.forEach((block, index) => {
    output = output.replace(`@@CODEBLOCK_${index}@@`, block);
  });
  return output;
}

function formatCount(value) {
  return Number(value || 0).toLocaleString();
}

function databaseOptions(health) {
  const databases = Array.isArray(health.available_databases) ? health.available_databases : [];
  return databases.map(database => ({
    value: database.source_database,
    label: database.label || database.source_database,
    objectCount: database.object_count || 0,
  }));
}

function populateDatabaseScope(health) {
  const previous = state.databaseScope;
  const options = databaseOptions(health);
  elements.databaseScope.innerHTML = '';

  const all = document.createElement('option');
  all.value = '';
  all.textContent = 'All Databases';
  elements.databaseScope.appendChild(all);

  options.forEach(option => {
    const node = document.createElement('option');
    node.value = option.value;
    node.textContent = `${option.label} (${formatCount(option.objectCount)})`;
    node.dataset.label = option.label;
    node.dataset.objectCount = String(option.objectCount);
    elements.databaseScope.appendChild(node);
  });

  if (previous && options.some(option => option.value === previous)) {
    elements.databaseScope.value = previous;
  } else {
    elements.databaseScope.value = '';
  }
  applyDatabaseScope(elements.databaseScope.value, { reset: false });
}

function applyDatabaseScope(value, { reset = true } = {}) {
  const selected = [...elements.databaseScope.options].find(option => option.value === value);
  state.databaseScope = value || '';
  state.databaseLabel = selected?.dataset.label || selected?.textContent || 'All Databases';
  if (!state.databaseScope) state.databaseLabel = 'All Databases';

  elements.activeDatabaseLabel.textContent = state.databaseLabel;
  elements.scopeNote.textContent = state.databaseScope
    ? `Questions will retrieve evidence only from ${state.databaseLabel}.`
    : 'Answers can use evidence from every indexed database.';

  if (reset) resetConversation({ reload: false });
}

async function loadHealth() {
  try {
    const response = await fetch('/api/health');
    const health = await response.json();
    state.health = health;
    populateDatabaseScope(health);
    document.querySelector('#objectCount').textContent = formatCount(health.object_count);
    document.querySelector('#schemaCount').textContent = formatCount(health.schema_count);
    document.querySelector('#chunkCount').textContent = formatCount(health.chunk_count);
    document.querySelector('#sourceCount').textContent = formatCount(health.source_count);
    document.querySelector('#providerBadge').textContent = `${health.provider || 'provider'} / ${health.model || 'model'}`;
    document.querySelector('#vectorBadge').textContent = health.vector_backend || 'vector';

    const ready = health.status === 'ready';
    const status = document.querySelector('#systemStatus');
    const detail = document.querySelector('#systemDetail');
    const dot = document.querySelector('#liveDot');
    status.textContent = ready ? 'System ready' : 'Setup required';
    detail.textContent = ready
      ? `${health.object_count} objects indexed with ${health.vector_backend}`
      : health.detail || readinessMessage(health);
    dot.className = `live-dot ${ready ? 'ready' : 'error'}`;
  } catch (error) {
    document.querySelector('#systemStatus').textContent = 'API unavailable';
    document.querySelector('#systemDetail').textContent = 'Start the SchemaLens server and refresh.';
    document.querySelector('#liveDot').className = 'live-dot error';
  }
}

function readinessMessage(health) {
  if (!health.provider_configured) return `Add the ${String(health.provider || '').toUpperCase()} API key in .env`;
  if (!health.embeddings_configured) return 'Add HUGGINGFACE_API_KEY in .env';
  if (!health.index_ready) return 'Run python -m schemalens index';
  if (!health.index_current) return 'Catalog changed; rebuild the index';
  return 'Review the SchemaLens configuration.';
}

function appendUserMessage(text) {
  const node = document.querySelector('#userMessageTemplate').content.cloneNode(true);
  node.querySelector('.message-body').textContent = text;
  node.querySelector('.message-label').textContent = `You / ${state.databaseLabel}`;
  elements.conversation.appendChild(node);
}

function appendTyping() {
  const wrapper = document.createElement('article');
  wrapper.className = 'message assistant-message typing-message';
  wrapper.innerHTML = '<div class="assistant-marker"><span></span></div><div class="typing-card"><span></span><span></span><span></span></div>';
  elements.conversation.appendChild(wrapper);
  scrollToBottom();
  return wrapper;
}

function appendCancelledMessage() {
  const wrapper = document.createElement('article');
  wrapper.className = 'message assistant-message cancelled-message';
  wrapper.innerHTML = `
    <div class="assistant-marker"><span></span></div>
    <div class="cancelled-card">
      <strong>Generation stopped</strong>
      <span>This question was cancelled and was not added to the conversation context.</span>
    </div>`;
  elements.conversation.appendChild(wrapper);
  scrollToBottom();
}

function appendAssistantMessage(data, isError = false) {
  const node = document.querySelector('#assistantMessageTemplate').content.cloneNode(true);
  const article = node.querySelector('.assistant-message');
  const body = node.querySelector('.message-body');
  body.innerHTML = renderMarkdown(data.answer);
  if (isError) body.classList.add('error-note');
  node.querySelector('.answer-meta').textContent = isError
    ? 'request interrupted'
    : `${data.provider} / ${data.elapsed_ms}ms`;
  const sourcesBlock = node.querySelector('.sources-block');
  if (!isError && data.sources?.length) {
    const toggle = document.createElement('button');
    toggle.type = 'button';
    toggle.className = 'sources-toggle';
    toggle.innerHTML = `Evidence trail <span>${data.sources.length}</span>`;
    const list = document.createElement('div');
    list.className = 'source-list';
    data.sources.forEach(source => {
      const card = document.createElement('article');
      card.className = 'source-card';
      card.innerHTML = `
        <header><strong title="${escapeHtml(source.identity)}">${escapeHtml(source.fully_qualified_name)}</strong><span class="source-type">${escapeHtml(source.object_type)}</span></header>
        <p>${escapeHtml(source.excerpt)}</p>
        <span class="source-reason">${escapeHtml(source.retrieval_reason)}</span>`;
      list.appendChild(card);
    });
    toggle.addEventListener('click', () => sourcesBlock.classList.toggle('open'));
    sourcesBlock.append(toggle, list);
  }
  elements.conversation.appendChild(node);
  scrollToBottom();
  return article;
}

function scrollToBottom() {
  requestAnimationFrame(() => {
    elements.conversation.scrollTop = elements.conversation.scrollHeight;
  });
}

async function ask(question) {
  if (state.busy || !question.trim()) return;
  const requestId = window.crypto?.randomUUID
    ? window.crypto.randomUUID()
    : `request_${Date.now()}_${Math.random().toString(36).slice(2)}`;
  const controller = new AbortController();
  const activeRequest = { id: requestId, controller, cancelled: false };
  state.activeRequest = activeRequest;
  state.busy = true;
  elements.send.hidden = true;
  elements.stop.hidden = false;
  elements.stop.disabled = false;
  elements.welcome?.remove();
  appendUserMessage(question);
  const typing = appendTyping();
  elements.input.value = '';
  resizeInput();

  try {
    const response = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      signal: controller.signal,
      body: JSON.stringify({
        message: question,
        history: state.history.slice(-10),
        request_id: requestId,
        database_scope: state.databaseScope || null,
      }),
    });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.detail || 'SchemaLens could not complete the request.');
    typing.remove();
    appendAssistantMessage(payload);
    state.history.push({ role: 'user', content: question });
    state.history.push({ role: 'assistant', content: payload.answer });
    state.history = state.history.slice(-20);
  } catch (error) {
    typing.remove();
    if (error.name === 'AbortError' || activeRequest.cancelled) {
      appendCancelledMessage();
    } else {
      appendAssistantMessage({ answer: error.message, provider: 'system', elapsed_ms: 0 }, true);
    }
  } finally {
    if (state.activeRequest === activeRequest) {
      state.activeRequest = null;
      state.busy = false;
      elements.send.hidden = false;
      elements.send.disabled = false;
      elements.stop.hidden = true;
      elements.stop.disabled = false;
      elements.input.focus();
    }
  }
}

async function stopCurrentRequest() {
  const activeRequest = state.activeRequest;
  if (!activeRequest || activeRequest.cancelled) return;
  activeRequest.cancelled = true;
  elements.stop.disabled = true;

  const cancellation = fetch(`/api/chat/${encodeURIComponent(activeRequest.id)}`, {
    method: 'DELETE',
  }).catch(() => null);
  activeRequest.controller.abort();
  await cancellation;
}

function resetConversation({ reload = true } = {}) {
  state.history = [];
  document.querySelectorAll('.message').forEach(node => node.remove());
  if (reload && !document.querySelector('#welcomeCard')) {
    window.location.reload();
  }
}

function resizeInput() {
  elements.input.style.height = 'auto';
  elements.input.style.height = `${Math.min(elements.input.scrollHeight, 140)}px`;
}

elements.form.addEventListener('submit', event => {
  event.preventDefault();
  ask(elements.input.value);
});

elements.input.addEventListener('keydown', event => {
  if (event.key === 'Enter' && !event.shiftKey) {
    event.preventDefault();
    elements.form.requestSubmit();
  }
});

elements.input.addEventListener('input', resizeInput);
elements.stop.addEventListener('click', stopCurrentRequest);
elements.newThread.addEventListener('click', async () => {
  await stopCurrentRequest();
  resetConversation();
});
elements.databaseScope.addEventListener('change', async event => {
  await stopCurrentRequest();
  applyDatabaseScope(event.target.value);
});
elements.menuToggle.addEventListener('click', () => elements.rail.classList.toggle('open'));
document.querySelectorAll('.prompt-chip').forEach(button => {
  button.addEventListener('click', () => {
    elements.rail.classList.remove('open');
    ask(button.textContent.trim());
  });
});

function revealConfiguredLogo() {
  elements.video.closest('.logo-stage').classList.add('has-video');
  elements.video.play().catch(() => null);
}

elements.video.muted = true;
elements.video.addEventListener('loadedmetadata', revealConfiguredLogo);
elements.video.addEventListener('canplay', revealConfiguredLogo);
elements.video.addEventListener('playing', revealConfiguredLogo);
elements.video.addEventListener('error', () => {
  elements.video.closest('.logo-stage').classList.remove('has-video');
});
if (elements.video.readyState >= HTMLMediaElement.HAVE_METADATA) {
  revealConfiguredLogo();
}

loadHealth();
elements.input.focus();
