const $ = (id) => document.getElementById(id);
const chat = $('chat');
const scope = $('scope');
const question = $('question');
const dialog = $('delete-dialog');
let documents = [];
let history = [];
let asking = false;
let uploading = false;
let deleting = false;
let selectedForDeletion = null;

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

function renderFiles() {
  const term = $('filter').value.trim().toLowerCase();
  const matches = documents.filter(({filename}) => filename.toLowerCase().includes(term));
  const list = $('files');
  list.replaceChildren();
  if (!matches.length) list.append(element('p', 'empty', term ? '没有匹配的文档' : '资料库暂无文档'));
  for (const doc of matches) {
    const row = element('div', 'file-row');
    const type = doc.filename.split('.').pop().toUpperCase().slice(0, 4);
    const info = element('div', 'file-info');
    const name = element('div', 'file-name', doc.filename);
    name.title = doc.filename;
    info.append(name, element('div', 'file-meta', `${doc.chunks} 个片段`));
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
    row.append(element('span', 'file-type', type), info, remove);
    list.append(row);
  }
}

function showFileStatus(message, error = false) {
  const status = $('file-status');
  status.textContent = message;
  status.classList.toggle('error', error);
  status.hidden = !message;
}

async function refresh() {
  try {
    const [health, files] = await Promise.all([api('/api/health'), api('/api/documents')]);
    const currentScope = scope.value;
    documents = files;
    $('file-count').textContent = files.length;
    $('chunk-count').textContent = `${health.chunks} 个片段`;
    $('status').textContent = health.llm_ready ? '模型已配置' : '模型未配置';
    $('status-dot').dataset.state = health.llm_ready ? 'ready' : 'warning';
    $('system-info').replaceChildren(
      element('p', '', `问答模型：${health.llm_model}`),
      element('p', '', `向量索引：${health.embedding_model}`)
    );
    scope.replaceChildren(new Option('全部文档', ''), ...files.map(doc => new Option(doc.filename, doc.file_id)));
    scope.value = files.some(doc => doc.file_id === currentScope) ? currentScope : '';
    if (scope.value !== currentScope) history = [];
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

function addMessage(role, text) {
  const message = element('article', `message ${role}`);
  const bubble = element('div', 'bubble', text);
  message.append(element('div', 'message-label', role === 'user' ? '你' : '知识库助手'), bubble);
  $('welcome').hidden = true;
  chat.append(message);
  chat.scrollTop = chat.scrollHeight;
  return {message, bubble};
}

function showSources(message, sources) {
  if (!sources?.length) return;
  const list = element('div', 'sources');
  list.append(element('p', '', '参考来源'));
  for (const [index, source] of sources.entries()) {
    const location = Number.isInteger(source.page)
      ? ` · 第 ${source.page + 1} 页`
      : Number.isInteger(source.chunk) ? ` · 片段 ${source.chunk + 1}` : '';
    const details = element('details', 'source');
    details.append(element('summary', '', `[${index + 1}] ${source.filename}${location}`));
    details.append(element('p', '', source.content));
    list.append(details);
  }
  message.append(list);
}

$('composer').onsubmit = async (event) => {
  event.preventDefault();
  const text = question.value.trim();
  if (asking || !text) return;
  asking = true;
  question.value = '';
  $('send').disabled = true;
  $('reset').disabled = true;
  scope.disabled = true;
  const fileId = scope.value;
  addMessage('user', text);
  const {message, bubble} = addMessage('assistant', '正在检索并生成回答…');
  try {
    const result = await api('/api/query', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({question: text, history, file_id: fileId || null})
    });
    bubble.textContent = result.answer;
    showSources(message, result.sources);
    if (scope.value === fileId) {
      history = [...history, {role: 'user', content: text}, {role: 'assistant', content: result.answer}].slice(-6);
    }
  } catch (error) {
    bubble.textContent = error.message;
    bubble.classList.add('error');
    if (!question.value) question.value = text;
  } finally {
    asking = false;
    $('send').disabled = false;
    $('reset').disabled = false;
    scope.disabled = false;
    message.scrollIntoView({block: 'nearest'});
  }
};

question.onkeydown = (event) => {
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing && event.keyCode !== 229) {
    event.preventDefault();
    $('composer').requestSubmit();
  }
};
$('reset').onclick = () => {
  history = [];
  chat.querySelectorAll('.message').forEach(message => message.remove());
  $('welcome').hidden = false;
  $('reset').disabled = true;
  question.value = '';
  question.focus();
};
scope.onchange = () => { history = []; };
$('filter').oninput = renderFiles;
document.querySelectorAll('.suggestions button').forEach(button => {
  button.onclick = () => {
    question.value = button.textContent;
    question.focus();
  };
});
refresh();
