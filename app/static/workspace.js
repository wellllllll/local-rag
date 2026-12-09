const $ = (id) => document.getElementById(id);
const chat = $('chat');
const scope = $('scope');
const knowledgeSwitch = $('use-knowledge-base');
const question = $('question');
const dialog = $('delete-dialog');
const sessionDialog = $('session-dialog');
let documents = [];
let sessions = [];
let messages = [];           // 当前会话的消息：{role, content, sources}
let currentSessionId = null; // null 表示尚未落库的新对话
let view = 'chat';
let asking = false;
let uploading = false;
let deleting = false;
let loadingSession = false;
let selectedForDeletion = null;
let sessionPendingDeletion = null;

const GROUP_LABELS = [['today', '今天'], ['yesterday', '昨天'], ['week', '最近 7 天'], ['older', '更早']];

function element(tag, className, content) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (content !== undefined) node.textContent = content;
  return node;
}

async function api(path, options) {
  const response = await fetch(path, options);
  const data = await response.json().catch(() => null);
  if (!response.ok || data === null) {
    const detail = typeof data?.detail === 'string' ? data.detail : `请求失败（${response.status}）`;
    throw new Error(detail);
  }
  return data;
}

const pad = (value) => String(value).padStart(2, '0');

function formatBytes(bytes) {
  if (!Number.isFinite(bytes)) return '';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}

function formatDate(seconds) {
  const date = new Date(seconds * 1000);
  return `${pad(date.getMonth() + 1)}-${pad(date.getDate())} ${pad(date.getHours())}:${pad(date.getMinutes())}`;
}

/* ------------------------------ 视图切换 ------------------------------ */

function syncUrl() {
  const url = new URL(location.href);
  if (view !== 'chat') url.searchParams.set('view', view);
  else url.searchParams.delete('view');
  if (currentSessionId) url.searchParams.set('session', currentSessionId);
  else url.searchParams.delete('session');
  history.replaceState(null, '', url);
}

function setView(next) {
  const views = ['chat', 'library', 'draft', 'model'];
  view = views.includes(next) ? next : 'chat';
  for (const name of views) $('view-' + name).hidden = view !== name;
  for (const item of document.querySelectorAll('.nav-item')) {
    if (item.dataset.view === view) item.setAttribute('aria-current', 'page');
    else item.removeAttribute('aria-current');
  }
  $('sidebar').classList.remove('open');
  $('sidebar-toggle').setAttribute('aria-expanded', 'false');
  syncUrl();
  if (view === 'chat') {
    chat.scrollTop = chat.scrollHeight;
    question.focus();
  }
}

/* ------------------------------ 模型设置 ------------------------------ */

let modelConfigs = null;
let selectedModel = null;
let savedModelForm = '';
let modelBusy = false;

function modelPayload() {
  return {
    id: selectedModel?.id ?? null,
    label: $('model-label').value.trim(),
    base_url: $('model-base-url').value.trim().replace(/\/+$/, ''),
    model: $('model-name').value.trim(),
    api_key: $('model-api-key').value.trim(),
    temperature: $('model-temperature').value === '' ? null : $('model-temperature').valueAsNumber,
    timeout: $('model-timeout').value === '' ? null : $('model-timeout').valueAsNumber,
    activate: false
  };
}

function setModelStatus(message, kind = '') {
  const status = $('model-status');
  status.textContent = message;
  status.classList.toggle('error', kind === 'error');
  status.classList.toggle('ok', kind === 'ok');
}

function modelFormDirty() {
  return savedModelForm !== JSON.stringify(modelPayload());
}

function syncModelActions() {
  const payload = modelPayload();
  const active = selectedModel && selectedModel.id === modelConfigs.active_id;
  const sameConnection = selectedModel?.api_key_set &&
    payload.base_url === selectedModel.base_url.replace(/\/+$/, '') &&
    payload.model === selectedModel.model;
  const key = $('model-api-key');
  key.required = !sameConnection;
  key.placeholder = sameConnection ? '留空保留此模型的密钥' : '输入该模型的 API Key';
  $('model-key-hint').textContent = sameConnection
    ? '此模型已保存密钥。填写新值可更新密钥。'
    : '新增模型，或修改网关 / 模型 ID 时，请填写对应的密钥。';
  $('model-save').textContent = active ? '保存并应用' : '保存配置';
  $('model-activate').hidden = !selectedModel || active;
  $('model-activate').disabled = modelFormDirty() || !selectedModel?.api_key_set;
  $('model-delete').hidden = !selectedModel || active;
}

function renderModelList() {
  const list = $('model-list');
  list.replaceChildren();
  for (const profile of modelConfigs.profiles) {
    const active = profile.id === modelConfigs.active_id;
    const button = element('button', 'secondary');
    button.type = 'button';
    button.disabled = modelBusy;
    button.setAttribute('aria-pressed', String(profile.id === selectedModel?.id));
    button.append(
      element('strong', '', profile.label || profile.model),
      element('small', 'draft-hint', [profile.label && profile.model, active && '使用中', !profile.api_key_set && '缺少密钥'].filter(Boolean).join(' · ') || profile.base_url)
    );
    button.onclick = () => {
      if (profile.id !== selectedModel?.id && (!modelFormDirty() || confirm('放弃未保存的修改？'))) {
        selectModel(profile);
      }
    };
    list.append(button);
  }
  if (!modelConfigs.profiles.length) {
    list.append(element('p', 'draft-hint', '还没有保存的模型，点击「新增」配置一个。'));
  }
}

function selectModel(profile) {
  selectedModel = profile;
  $('model-form-title').textContent = profile ? '编辑模型' : '新增模型';
  $('model-label').value = profile?.label || '';
  $('model-base-url').value = profile?.base_url || '';
  $('model-name').value = profile?.model || '';
  $('model-temperature').value = profile?.temperature ?? '';
  $('model-timeout').value = profile?.timeout ?? '';
  $('model-api-key').value = '';
  $('model-api-key').type = 'password';
  $('model-key-toggle').textContent = '显示';
  savedModelForm = JSON.stringify(modelPayload());
  setModelStatus('');
  renderModelList();
  syncModelActions();
}

function renderModelConfigs(configs, selectedId) {
  modelConfigs = configs;
  const active = configs.profiles.find(profile => profile.id === configs.active_id);
  $('model-source').textContent = active?.label || configs.model || '尚未配置';
  $('model-active-detail').textContent = [
    active ? '页面配置' : '环境变量 .env',
    active?.label && active.model,
    configs.base_url,
    !configs.ready && '缺少连接配置'
  ].filter(Boolean).join(' · ');
  $('model-reset').hidden = !active;
  const env = configs.environment;
  $('model-reset').textContent = env.ready ? '切换到 .env 默认模型' : '停用页面模型';
  const selected = selectedId === undefined
    ? active || configs.profiles[0]
    : configs.profiles.find(profile => profile.id === selectedId);
  selectModel(selected ?? null);
}

function setModelBusy(busy) {
  modelBusy = busy;
  $('model-fields').disabled = busy || !modelConfigs;
  $('model-new').disabled = busy || !modelConfigs;
  $('model-reset').disabled = busy || !modelConfigs;
  for (const button of $('model-list').querySelectorAll('button')) button.disabled = busy;
}

async function runModelAction(pending, failure, action) {
  setModelBusy(true);
  setModelStatus(pending);
  try {
    await action();
  } catch (error) {
    setModelStatus(`${failure}：${error.message}`, 'error');
  } finally {
    setModelBusy(false);
  }
}

async function loadModelConfig() {
  await runModelAction('正在读取…', '读取配置失败', async () => {
    renderModelConfigs(await api('/api/model-config'));
  });
}

function sendModelForm(path, method, payload) {
  return api(path, {method, headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload)});
}

$('model-form').oninput = () => {
  syncModelActions();
  setModelStatus('');
};

$('model-new').onclick = () => {
  if (selectedModel && (!modelFormDirty() || confirm('放弃未保存的修改？'))) selectModel(null);
  $('model-label').focus();
};

$('model-key-toggle').onclick = () => {
  const key = $('model-api-key');
  key.type = key.type === 'password' ? 'text' : 'password';
  $('model-key-toggle').textContent = key.type === 'password' ? '显示' : '隐藏';
};

$('model-form').onsubmit = async (event) => {
  event.preventDefault();
  const payload = modelPayload();
  await runModelAction('正在保存…', '保存失败', async () => {
    const result = await sendModelForm('/api/model-config', 'PUT', payload);
    renderModelConfigs(result, result.saved_id);
    setModelStatus(result.active_id === result.saved_id ? '已保存并应用到当前模型。' : '已保存。点击「启用此模型」即可切换。', 'ok');
    await refresh();
  });
};

$('model-test').onclick = async () => {
  if (!$('model-form').reportValidity()) return;
  const payload = modelPayload();
  await runModelAction('正在测试连接…', '测试失败', async () => {
    const result = await sendModelForm('/api/model-config/test', 'POST', payload);
    setModelStatus(result.message, result.ok ? 'ok' : 'error');
  });
};

$('model-activate').onclick = async () => {
  const id = selectedModel.id;
  await runModelAction('正在切换…', '切换失败', async () => {
    renderModelConfigs(await api(`/api/model-config/${encodeURIComponent(id)}/activate`, {method: 'POST'}), id);
    setModelStatus('已切换当前模型。', 'ok');
    await refresh();
  });
};

$('model-reset').onclick = async () => {
  if (!modelConfigs.environment.ready && !confirm('环境变量未配置完整，停用后问答和文档生成将不可用。继续吗？')) return;
  if (modelFormDirty() && !confirm('放弃未保存的修改？')) return;
  const id = selectedModel?.id;
  await runModelAction('正在切换…', '切换失败', async () => {
    renderModelConfigs(await api('/api/model-config', {method: 'DELETE'}), id);
    setModelStatus('已切换到 .env 配置，已保存的模型仍可启用。', 'ok');
    await refresh();
  });
};

$('model-delete').onclick = async () => {
  if (!confirm(`删除「${selectedModel.label || selectedModel.model}」及其保存的密钥？`)) return;
  const id = selectedModel.id;
  await runModelAction('正在删除…', '删除失败', async () => {
    renderModelConfigs(await api(`/api/model-config/${encodeURIComponent(id)}`, {method: 'DELETE'}));
    setModelStatus('模型配置已删除。', 'ok');
  });
};

/* ------------------------------ 资料库 ------------------------------ */

function renderFiles() {
  const term = $('filter').value.trim().toLowerCase();
  const matches = documents.filter(({filename}) => filename.toLowerCase().includes(term));
  const table = $('files');
  table.replaceChildren();
  $('doc-count').textContent = documents.length;
  if (!matches.length) {
    table.append(element('p', 'empty', term ? '没有匹配的文档' : '资料库还没有文档，先在上面上传一份吧'));
    return;
  }
  const head = element('div', 'doc-head');
  head.setAttribute('role', 'row');
  for (const label of ['文档', '片段', '大小', '上传时间', '']) {
    const cell = element('div', 'doc-cell', label);
    cell.setAttribute('role', 'columnheader');
    head.append(cell);
  }
  table.append(head);

  for (const doc of matches) {
    const row = element('div', 'doc-row');
    row.setAttribute('role', 'row');
    const type = doc.filename.split('.').pop().toUpperCase().slice(0, 4);
    const main = element('div', 'doc-main');
    main.setAttribute('role', 'cell');
    const info = element('div', 'file-info');
    const name = element('div', 'file-name', doc.filename);
    name.title = doc.filename;
    const meta = [`${doc.chunks} 个片段`];
    if (Number.isFinite(doc.size)) meta.push(formatBytes(doc.size));
    if (doc.uploaded_at) meta.push(`上传于 ${formatDate(doc.uploaded_at)}`);
    info.append(name, element('div', 'file-meta', meta.join(' · ')));
    main.append(element('span', 'file-type', type), info);

    const actions = element('div', 'doc-actions');
    actions.setAttribute('role', 'cell');
    const ask = element('button', 'ask-file', '仅检索此文档');
    ask.type = 'button';
    ask.disabled = asking || deleting;
    ask.setAttribute('aria-label', `仅检索 ${doc.filename}`);
    ask.onclick = () => askWithFile(doc.file_id);
    const remove = element('button', 'remove', '删除');
    remove.type = 'button';
    remove.disabled = deleting;
    remove.setAttribute('aria-label', `删除 ${doc.filename}`);
    remove.onclick = () => {
      selectedForDeletion = doc;
      $('delete-name').textContent = doc.filename;
      dialog.returnValue = '';
      dialog.showModal();
    };
    actions.append(ask, remove);

    const cells = [
      `${doc.chunks}`,
      Number.isFinite(doc.size) ? formatBytes(doc.size) : '—',
      doc.uploaded_at ? formatDate(doc.uploaded_at) : '—'
    ];
    row.append(main, ...cells.map(text => {
      const cell = element('div', 'doc-cell', text);
      cell.setAttribute('role', 'cell');
      return cell;
    }), actions);
    table.append(row);
  }
}

function showFileStatus(message, error = false) {
  const status = $('file-status');
  status.textContent = message;
  status.classList.toggle('error', error);
  status.hidden = !message;
}

function updateScopeChip() {
  const chip = $('scope-chip');
  const doc = documents.find(item => item.file_id === scope.value);
  chip.hidden = !knowledgeSwitch.checked || !doc;
  if (doc) {
    chip.textContent = `仅检索：${doc.filename}`;
    chip.title = doc.filename;
  }
}

async function refresh() {
  try {
    const [health, files] = await Promise.all([api('/api/health'), api('/api/documents')]);
    const currentScope = scope.value;
    documents = files;
    $('file-count').textContent = files.length;
    $('doc-total').textContent = files.length;
    $('chunk-count').textContent = health.chunks;
    $('status').textContent = health.llm_ready ? '模型已配置' : '模型未配置';
    $('status-dot').dataset.state = health.llm_ready ? 'ready' : 'warning';
    $('system-info').replaceChildren(
      element('p', '', `问答模型：${health.llm_model}${health.llm_source === 'page' ? '（页面配置）' : ''}`),
      element('p', '', `向量索引：${health.embedding_model}`)
    );
    scope.replaceChildren(new Option('全部文档', ''), ...files.map(doc => new Option(doc.filename, doc.file_id)));
    scope.value = files.some(doc => doc.file_id === currentScope) ? currentScope : '';
    const draftScope = $('draft-scope');
    const selected = draftScope.selectedOptions[0];
    draftScope.replaceChildren(...Array.from(scope.options, option => option.cloneNode(true)));
    if (selected?.value && !files.some(doc => doc.file_id === selected.value)) {
      draftScope.add(new Option(`已移除：${selected.textContent.replace(/^已移除：/, '')}`, selected.value));
    }
    draftScope.value = selected?.value || '';
    updateScopeChip();
    renderFiles();
    return true;
  } catch {
    $('status').textContent = '连接失败';
    $('status-dot').dataset.state = 'error';
    $('system-info').replaceChildren(element('p', '', '无法读取知识库状态，请刷新页面重试。'));
    return false;
  }
}

dialog.onclose = async () => {
  const doc = selectedForDeletion;
  selectedForDeletion = null;
  if (dialog.returnValue !== 'delete' || !doc) return;
  deleting = true;
  renderFiles();
  try {
    await api('/api/documents/' + encodeURIComponent(doc.file_id), {method: 'DELETE'});
    documents = documents.filter(item => item.file_id !== doc.file_id);
    const refreshed = await refresh();
    showFileStatus(refreshed ? `已删除 ${doc.filename}` : '文档已删除，列表刷新失败。', !refreshed);
  } catch (error) {
    showFileStatus(error.message, true);
  } finally {
    deleting = false;
    renderFiles();
  }
};

const drop = $('drop');
const fileInput = $('file');
drop.onclick = () => fileInput.click();
fileInput.onchange = () => {
  upload([...fileInput.files]);
  fileInput.value = '';
};
drop.ondragover = (event) => {
  event.preventDefault();
  if (!uploading) drop.classList.add('over');
};
drop.ondragleave = () => drop.classList.remove('over');
drop.ondrop = (event) => {
  event.preventDefault();
  drop.classList.remove('over');
  upload([...event.dataTransfer.files]);
};
// 避免把文件拖到页面其他位置时浏览器直接打开文件。
window.addEventListener('dragover', (event) => event.preventDefault());
window.addEventListener('drop', (event) => event.preventDefault());

async function upload(files) {
  if (uploading || !files.length) return;
  uploading = true;
  drop.disabled = true;
  const errors = [];
  let successes = 0;
  try {
    for (const [index, file] of files.entries()) {
      showFileStatus(`正在入库（${index + 1}/${files.length}）：${file.name}`);
      if (file.size > 30 * 1024 * 1024) {
        errors.push(`${file.name}：超过 30 MB 上限`);
        continue;
      }
      const body = new FormData();
      body.append('file', file);
      try {
        await api('/api/upload', {method: 'POST', body});
        successes += 1;
      } catch (error) {
        errors.push(`${file.name}：${error.message}`);
      }
    }
    if (!(await refresh()) && successes) errors.push('列表刷新失败，请刷新页面。');
    showFileStatus([`成功入库 ${successes} / ${files.length} 个文件`, ...errors].join('\n'), errors.length > 0);
  } finally {
    uploading = false;
    drop.disabled = false;
  }
}

function askWithFile(fileId) {
  if (asking || loadingSession) return;
  setKnowledgeMode(true);
  if (messages.length) {
    startNewSession('已切换为仅检索该文档，已开启新对话；之前的问答保存在左侧历史会话中。');
  } else {
    setView('chat');
  }
  scope.value = fileId;
  updateScopeChip();
  question.focus();
}

/* ------------------------------ 对话区 ------------------------------ */

function addMessage(role, text) {
  const message = element('article', `message ${role}`);
  const bubble = element('div', 'bubble', text);
  const assistantLabel = knowledgeSwitch.checked ? '知识库助手' : '聊天助手';
  message.append(element('div', 'message-label', role === 'user' ? '你' : assistantLabel), bubble);
  $('welcome').hidden = true;
  chat.append(message);
  chat.scrollTop = chat.scrollHeight;
  return {message, bubble};
}

function sourceLabel(source) {
  const location = Number.isInteger(source.page)
    ? ` · 第 ${source.page + 1} 页`
    : Number.isInteger(source.chunk_start) && Number.isInteger(source.chunk_end)
      ? ` · 片段 ${source.chunk_start + 1}–${source.chunk_end + 1}`
      : Number.isInteger(source.chunk) ? ` · 片段 ${source.chunk + 1}` : '';
  return source.filename + location;
}

function showSources(message, sources) {
  if (!sources?.length) return;
  const list = element('div', 'sources');
  list.append(element('p', '', '参考来源'));
  for (const [index, source] of sources.entries()) {
    const details = element('details', 'source');
    details.append(element('summary', '', `[${index + 1}] ${sourceLabel(source)}`));
    details.append(element('p', '', source.content));
    list.append(details);
  }
  message.append(list);
}

function clearNotices() {
  chat.querySelectorAll('.chat-notice').forEach(node => node.remove());
}

function showNotice(text) {
  clearNotices();
  chat.append(element('p', 'chat-notice', text));
}

function renderConversation() {
  chat.querySelectorAll('.message, .chat-notice').forEach(node => node.remove());
  $('welcome').hidden = messages.length > 0;
  for (const item of messages) {
    const {message} = addMessage(item.role, item.content);
    showSources(message, item.sources);
  }
}

function updateHeading(title) {
  $('chat-title').textContent = title || (knowledgeSwitch.checked ? '知识问答' : '通用聊天');
}

function setKnowledgeMode(enabled) {
  knowledgeSwitch.checked = enabled;
  $('scope-field').hidden = !enabled;
  $('chat-description').textContent = enabled ? '从你的资料中寻找答案' : '通用聊天 · 直接向模型提问';
  $('welcome-title').textContent = enabled ? '今天想查什么？' : '今天想聊什么？';
  $('welcome-description').textContent = enabled
    ? '上传资料后开始提问，回答中的引用可以展开查看原文。'
    : '可以提问、讨论想法，也可以接着上一轮追问。';
  $('knowledge-suggestions').hidden = !enabled;
  updateScopeChip();
}

function applyScope(fileId) {
  scope.value = documents.some(doc => doc.file_id === fileId) ? fileId : '';
  updateScopeChip();
}

function setBusy(busy) {
  $('send').disabled = busy;
  $('new-chat').disabled = busy;
  scope.disabled = busy;
  knowledgeSwitch.disabled = busy;
}

/* ------------------------------ 历史会话 ------------------------------ */

function formatTime(seconds) {
  const date = new Date(seconds * 1000);
  const now = new Date();
  const clock = `${pad(date.getHours())}:${pad(date.getMinutes())}`;
  const sameDay = (a, b) => a.toDateString() === b.toDateString();
  const yesterday = new Date(now.getFullYear(), now.getMonth(), now.getDate() - 1);
  if (sameDay(date, now)) return `今天 ${clock}`;
  if (sameDay(date, yesterday)) return `昨天 ${clock}`;
  if (now - date < 7 * 86400000) return `周${'日一二三四五六'[date.getDay()]} ${clock}`;
  return `${date.getMonth() + 1}月${date.getDate()}日`;
}

function groupSessions(list) {
  const now = new Date();
  const today = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime() / 1000;
  const day = 86400;
  const groups = {today: [], yesterday: [], week: [], older: []};
  for (const session of list) {
    const updated = session.updated_at || 0;
    if (updated >= today) groups.today.push(session);
    else if (updated >= today - day) groups.yesterday.push(session);
    else if (updated >= today - 7 * day) groups.week.push(session);
    else groups.older.push(session);
  }
  return groups;
}

function sessionRow(session) {
  const row = element('div', 'session-row');
  row.setAttribute('role', 'listitem');
  if (session.id === currentSessionId) row.classList.add('active');
  const open = element('button', 'session-open');
  open.type = 'button';
  open.disabled = asking || loadingSession;
  if (session.id === currentSessionId) open.setAttribute('aria-current', 'true');
  const title = element('span', 'session-title', session.title || '新对话');
  title.title = session.title || '新对话';
  const rounds = Math.max(1, Math.round((session.message_count || 0) / 2));
  open.append(title, element('span', 'session-meta', `${rounds} 轮问答 · ${formatTime(session.updated_at)}`));
  open.onclick = () => openSession(session.id);

  const actions = element('div', 'session-actions');
  const rename = element('button', 'session-action', '✎');
  rename.type = 'button';
  rename.title = '重命名';
  rename.disabled = asking || loadingSession;
  rename.setAttribute('aria-label', `重命名 ${session.title}`);
  rename.onclick = () => beginRename(row, session);
  const remove = element('button', 'session-action', '✕');
  remove.type = 'button';
  remove.title = '删除';
  remove.disabled = asking || loadingSession;
  remove.setAttribute('aria-label', `删除 ${session.title}`);
  remove.onclick = () => {
    sessionPendingDeletion = session;
    $('session-delete-name').textContent = session.title;
    sessionDialog.returnValue = '';
    sessionDialog.showModal();
  };
  actions.append(rename, remove);
  row.append(open, actions);
  return row;
}

function renderSessions() {
  const term = $('session-filter').value.trim().toLowerCase();
  const matches = sessions.filter(session =>
    `${session.title} ${session.preview || ''}`.toLowerCase().includes(term));
  const list = $('sessions');
  list.replaceChildren();
  $('session-count').textContent = sessions.length;
  if (!matches.length) {
    list.append(element('p', 'empty', term ? '没有匹配的会话' : '还没有历史会话，提问后会自动保存'));
    return;
  }
  const groups = groupSessions(matches);
  for (const [key, label] of GROUP_LABELS) {
    if (!groups[key].length) continue;
    list.append(element('p', 'group-label', label));
    for (const session of groups[key]) list.append(sessionRow(session));
  }
}

function upsertSession(session) {
  sessions = [session, ...sessions.filter(item => item.id !== session.id)]
    .sort((a, b) => (b.updated_at || 0) - (a.updated_at || 0));
}

async function refreshSessions() {
  try {
    sessions = await api('/api/sessions');
    if (currentSessionId && !sessions.some(session => session.id === currentSessionId)) {
      // 当前会话在别处被删除，回到新对话。
      startNewSession();
      return;
    }
  } catch {
    // 读取失败时保留现有列表，不影响提问。
  }
  renderSessions();
}

function beginRename(row, session) {
  if (asking || loadingSession) return;
  const input = element('input', 'session-rename');
  input.type = 'text';
  input.value = session.title || '';
  input.maxLength = 60;
  input.setAttribute('aria-label', '会话标题');
  let finished = false;
  const finish = async (commit) => {
    if (finished) return;
    finished = true;
    const value = input.value.trim();
    if (!commit || !value || value === session.title) {
      renderSessions();
      return;
    }
    try {
      const updated = await api('/api/sessions/' + encodeURIComponent(session.id), {
        method: 'PATCH',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({title: value})
      });
      sessions = sessions.map(item => item.id === session.id ? {...item, title: updated.title} : item);
      if (currentSessionId === session.id) updateHeading(updated.title);
    } catch (error) {
      showNotice(`重命名失败：${error.message}`);
    }
    renderSessions();
  };
  input.onkeydown = (event) => {
    if (event.key === 'Enter') {
      event.preventDefault();
      finish(true);
    } else if (event.key === 'Escape') {
      event.preventDefault();
      finish(false);
    }
  };
  input.onblur = () => finish(true);
  row.replaceChildren(input);
  input.focus();
  input.select();
}

async function openSession(sessionId) {
  if (asking || loadingSession) return;
  if (sessionId === currentSessionId) {
    setView('chat');
    return;
  }
  loadingSession = true;
  setBusy(true);
  renderSessions();
  try {
    const detail = await api('/api/sessions/' + encodeURIComponent(sessionId));
    currentSessionId = detail.id;
    setKnowledgeMode(detail.use_knowledge_base !== false);
    messages = (detail.messages || []).map(item => ({
      role: item.role,
      content: item.content,
      sources: item.sources || []
    }));
    renderConversation();
    applyScope(detail.file_id);
    updateHeading(detail.title);
    setView('chat');
  } catch (error) {
    setView('chat');
    showNotice(`无法打开该会话：${error.message}`);
  } finally {
    loadingSession = false;
    setBusy(false);
    renderSessions();
  }
}

function startNewSession(notice) {
  currentSessionId = null;
  messages = [];
  renderConversation();
  if (notice) showNotice(notice);
  updateHeading();
  setView('chat');
  renderSessions();
}

sessionDialog.onclose = async () => {
  const session = sessionPendingDeletion;
  sessionPendingDeletion = null;
  if (sessionDialog.returnValue !== 'delete' || !session) return;
  try {
    await api('/api/sessions/' + encodeURIComponent(session.id), {method: 'DELETE'});
    sessions = sessions.filter(item => item.id !== session.id);
    if (currentSessionId === session.id) startNewSession();
    else renderSessions();
  } catch (error) {
    showNotice(`删除会话失败：${error.message}`);
  }
};

/* ------------------------------ 提问 ------------------------------ */

$('composer').onsubmit = async (event) => {
  event.preventDefault();
  const text = question.value.trim();
  if (asking || loadingSession || !text) return;
  asking = true;
  setBusy(true);
  question.value = '';
  autosize();
  const useKnowledgeBase = knowledgeSwitch.checked;
  const fileId = useKnowledgeBase ? scope.value : '';
  const history = messages.slice(-6).map(({role, content}) => ({role, content}));
  clearNotices();
  addMessage('user', text);
  const {message, bubble} = addMessage('assistant', useKnowledgeBase ? '正在检索并生成回答…' : '正在生成回答…');
  try {
    const result = await api('/api/query', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        question: text,
        history,
        use_knowledge_base: useKnowledgeBase,
        file_id: fileId || null,
        session_id: currentSessionId
      })
    });
    bubble.textContent = result.answer;
    showSources(message, result.sources);
    messages = [
      ...messages,
      {role: 'user', content: text, sources: []},
      {role: 'assistant', content: result.answer, sources: result.sources || []}
    ];
    if (result.session) {
      currentSessionId = result.session.id;
      upsertSession(result.session);
      updateHeading(result.session.title);
      syncUrl();
    }
  } catch (error) {
    bubble.textContent = error.message;
    bubble.classList.add('error');
    if (!question.value) question.value = text;
    autosize();
  } finally {
    asking = false;
    setBusy(false);
    renderSessions();
    renderFiles();
    message.scrollIntoView({block: 'nearest'});
  }
};

question.onkeydown = (event) => {
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing && event.keyCode !== 229) {
    event.preventDefault();
    $('composer').requestSubmit();
  }
};

/* 输入框随内容自动增高（上限由 CSS 的 max-height 控制，超出后内部滚动）。
   不使用手动拖拽手柄，避免右下角的拖拽角与「发送」按钮挤在一起。 */
function autosize() {
  question.style.height = 'auto';
  question.style.height = `${question.scrollHeight}px`;
}
question.addEventListener('input', autosize);

$('new-chat').onclick = () => {
  if (!asking && !loadingSession) startNewSession();
};

$('sidebar-toggle').onclick = () => {
  const open = $('sidebar').classList.toggle('open');
  $('sidebar-toggle').setAttribute('aria-expanded', String(open));
};

document.querySelectorAll('.nav-item').forEach(item => {
  item.onclick = () => setView(item.dataset.view);
});

scope.onchange = () => {
  updateScopeChip();
  // 检索范围变化后上下文不再适用：开启新对话，旧记录保留在历史会话中。
  if (messages.length) {
    startNewSession('已切换检索范围，已开启新对话；之前的问答保存在左侧历史会话中。');
  }
};

knowledgeSwitch.onchange = () => {
  setKnowledgeMode(knowledgeSwitch.checked);
  const notice = messages.length ? '已切换问答模式并开启新对话，之前的问答保存在历史会话中。' : undefined;
  startNewSession(notice);
  knowledgeSwitch.focus();
};

$('filter').oninput = renderFiles;
$('session-filter').oninput = renderSessions;
document.querySelectorAll('.suggestions button').forEach(button => {
  button.onclick = () => {
    question.value = button.textContent;
    autosize();
    question.focus();
  };
});

autosize();

(async function init() {
  const params = new URLSearchParams(location.search);
  const requestedView = params.get('view');
  setView(requestedView);
  await refresh();
  await loadModelConfig();
  await refreshSessions();
  const wanted = params.get('session');
  const initialView = view;
  if (wanted && sessions.some(session => session.id === wanted)) {
    await openSession(wanted);
    if (initialView !== 'chat') setView(initialView);
  }
})();
