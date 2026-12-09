(() => {
  const form = $('draft-form');
  const fields = $('draft-fields');
  const outline = $('draft-outline');
  const generate = $('draft-generate');
  const editor = $('draft-markdown');
  const preview = $('draft-preview');
  const sourceList = $('draft-sources');
  const status = $('draft-status');
  let pendingDraft = null;
  let draftTopic = '';
  let draftSources = [];

  function setStatus(message, error = false) {
    status.textContent = message;
    status.classList.toggle('error', error);
  }

  function readSettings() {
    return {
      topic: $('draft-topic').value.trim(),
      requirements: $('draft-requirements').value.trim(),
      file_id: $('draft-scope').value || null
    };
  }

  function draftRequest(payload) {
    return {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(payload)
    };
  }

  async function requestSection(payload, onText) {
    const response = await fetch('/api/drafts/section/stream', draftRequest(payload));
    if (!response.ok) {
      const data = await response.json().catch(() => null);
      throw new Error(typeof data?.detail === 'string' ? data.detail : `章节请求失败（HTTP ${response.status}）。`);
    }
    if (!response.body || !response.headers.get('Content-Type')?.startsWith('application/x-ndjson')) {
      throw new Error('章节接口未返回流式数据，请检查服务版本和网关配置。');
    }
    const requestId = response.headers.get('X-Request-ID');
    const interrupted = '章节响应中断，请重试。' + (requestId ? ' 请求编号 ' + requestId : '');
    let pending = '';
    try {
      for await (const chunk of response.body.pipeThrough(new TextDecoderStream())) {
        const lines = (pending + chunk).split('\n');
        pending = lines.pop();
        for (const line of lines) {
          if (!line) continue;
          const event = JSON.parse(line);
          if (event.type === 'delta') onText(event.text);
          if (event.type === 'done') return {markdown: event.markdown, sources: event.sources};
          if (event.type === 'error') throw new Error(event.detail);
        }
      }
    } catch (error) {
      if (error instanceof TypeError || error instanceof SyntaxError) throw new Error(interrupted, {cause: error});
      throw error;
    }
    throw new Error(interrupted);
  }

  function resetProgress() {
    pendingDraft = null;
    generate.textContent = draftTopic ? '重新生成草稿' : '生成草稿';
  }

  form.oninput = resetProgress;

  form.onsubmit = async (event) => {
    event.preventDefault();
    const settings = readSettings();
    if (fields.disabled || !settings.topic) return;
    fields.disabled = true;
    setStatus('正在检索资料并拟写大纲…');
    try {
      const result = await api('/api/drafts/outline', draftRequest(settings));
      outline.value = result.sections.join('\n');
      resetProgress();
      setStatus('大纲已生成。你可以调整章节，再生成草稿。');
    } catch (error) {
      setStatus(error.message, true);
    } finally {
      fields.disabled = false;
    }
  };

  function markdownText(value) {
    return value.replace(/[\\`*_{}\[\]<>#!~|]/g, '\\$&');
  }

  function showDraft(topic, sections, {chapters, partial}, streaming) {
    const parts = chapters.map(chapter => chapter.markdown);
    if (partial) parts.push(partial);
    editor.value = [
      '# ' + markdownText(topic),
      ...parts.map((text, index) => '## ' + markdownText(sections[index]) + '\n\n' + text)
    ].join('\n\n') + '\n';
    draftTopic = topic;
    draftSources = chapters.flatMap(chapter => chapter.sources);
    const note = $('draft-preview-note');
    note.hidden = !partial;
    note.textContent = streaming ? '本章正在生成，完成后会核验引用。' : '本章生成中断，以下草稿含未核验的正文。';
    const result = $('draft-result');
    const firstPreview = result.hidden;
    result.hidden = false;
    renderPreview();
    if (firstPreview && !$('view-draft').hidden) {
      $('draft-result-title').scrollIntoView({block: 'nearest'});
    }
  }

  generate.onclick = async () => {
    const settings = readSettings();
    const sections = outline.value.split('\n').map(line => line.trim().replace(/\s+/g, ' ')).filter(Boolean);
    if (fields.disabled) return;
    if (!settings.topic) {
      setStatus('请输入文档主题。', true);
      $('draft-topic').focus();
      return;
    }
    if (!sections.length || sections.length > 8 || sections.some(title => Array.from(title).length > 120)
        || new Set(sections).size !== sections.length) {
      setStatus('请输入 1–8 个不同的章节标题，每个标题最多 120 字。', true);
      outline.focus();
      return;
    }

    const payload = {...settings, sections};
    const key = JSON.stringify(payload);
    if (pendingDraft?.key !== key) pendingDraft = {key, chapters: [], partial: ''};
    const progress = pendingDraft;
    const {chapters} = progress;
    fields.disabled = true;
    editor.readOnly = true;
    $('draft-edit').disabled = true;
    $('draft-download').disabled = true;
    let frame = null;
    const showProgress = (streaming) => {
      if (frame !== null) cancelAnimationFrame(frame);
      frame = null;
      showDraft(settings.topic, sections, progress, streaming);
    };
    try {
      for (let index = chapters.length; index < sections.length; index += 1) {
        setStatus(`正在生成第 ${index + 1}/${sections.length} 章 · ${sections[index]}`);
        let text = '';
        const chapter = await requestSection({...payload, section_index: index}, (delta) => {
          text += delta;
          progress.partial = text;
          if (frame === null) frame = requestAnimationFrame(() => showProgress(true));
        });
        chapters.push(chapter);
        progress.partial = '';
        showProgress(true);
      }
      resetProgress();
      setStatus(`草稿已生成，共 ${chapters.length} 章，引用 ${draftSources.length} 处资料片段。`);
    } catch (error) {
      if (progress.partial) showProgress(false);
      setStatus(`第 ${chapters.length + 1} 章生成失败。已完成 ${chapters.length}/${sections.length} 章。${error.message}`, true);
      generate.textContent = '继续生成草稿';
    } finally {
      fields.disabled = false;
      editor.readOnly = false;
      $('draft-edit').disabled = false;
      $('draft-download').disabled = false;
    }
  };

  function appendInline(node, line, references) {
    const inline = /\\([\\`*_{}\[\]<>#!~|])|\[([0-9]+\.[0-9]+)\]|\*\*([^*]+)\*\*|`([^`]+)`/g;
    let offset = 0;
    for (const match of line.matchAll(inline)) {
      node.append(line.slice(offset, match.index));
      const [, literal, citation, bold, code] = match;
      const reference = references.get(citation);
      if (reference) {
        const button = element('button', 'draft-citation', match[0]);
        button.type = 'button';
        button.setAttribute('aria-label', '查看来源 ' + citation);
        button.onclick = () => {
          reference.open = true;
          reference.querySelector('summary').focus();
        };
        node.append(button);
      } else if (bold) {
        const strong = element('strong');
        appendInline(strong, bold, references);
        node.append(strong);
      }
      else if (code) node.append(element('code', '', code));
      else node.append(literal ?? match[0]);
      offset = match.index + match[0].length;
    }
    node.append(line.slice(offset));
  }

  function renderPreview() {
    preview.replaceChildren();
    sourceList.replaceChildren();
    const references = new Map();
    if (draftSources.length) sourceList.append(element('h4', '', '参考来源'));
    for (const source of draftSources) {
      const details = element('details', 'source');
      details.append(
        element('summary', '', `[${source.citation}] ${sourceLabel(source)}`),
        element('p', '', source.content)
      );
      sourceList.append(details);
      references.set(source.citation, details);
    }

    let list = null;
    let paragraph = null;
    let code = null;
    for (const line of editor.value.split('\n')) {
      if (/^\s*```/.test(line)) {
        if (code) code = null;
        else {
          code = element('code');
          const block = element('pre');
          block.append(code);
          preview.append(block);
        }
        list = paragraph = null;
        continue;
      }
      if (code) {
        code.append(line + '\n');
        continue;
      }
      const heading = line.match(/^(#{1,6})\s+(.*)$/);
      const item = line.match(/^\s*([-*+]|\d+[.)])\s+(.*)$/);
      const quote = line.match(/^>\s*(.*)$/);
      if (item) {
        const tag = item[1].length === 1 ? 'ul' : 'ol';
        if (!list || list.localName !== tag) {
          list = element(tag);
          if (tag === 'ol') list.start = Number.parseInt(item[1], 10);
          preview.append(list);
        }
        const entry = element('li');
        appendInline(entry, item[2], references);
        list.append(entry);
        paragraph = null;
        continue;
      }
      list = null;
      if (heading || quote) {
        const block = element(heading ? 'h' + heading[1].length : 'blockquote');
        appendInline(block, heading ? heading[2] : quote[1], references);
        preview.append(block);
        paragraph = null;
      } else if (line.trim()) {
        if (!paragraph) {
          paragraph = element('p');
          preview.append(paragraph);
        } else paragraph.append(document.createElement('br'));
        appendInline(paragraph, line, references);
      } else paragraph = null;
    }
  }

  $('draft-edit').onclick = () => {
    editor.hidden = !editor.hidden;
    $('draft-edit').textContent = editor.hidden ? '编辑 Markdown' : '完成编辑';
    $('draft-edit').setAttribute('aria-expanded', String(!editor.hidden));
    if (!editor.hidden) editor.focus();
  };
  editor.oninput = renderPreview;

  $('draft-download').onclick = () => {
    const body = editor.value.trimEnd();
    const references = new Set(Array.from(body.matchAll(/\[([0-9]+\.[0-9]+)\]/g), match => match[1]));
    const sources = draftSources.filter(source => references.has(source.citation))
      .map(source => `- [${source.citation}] ${markdownText(sourceLabel(source))}`);
    const appendix = sources.length ? '\n\n## 参考来源\n\n' + sources.join('\n') : '';
    const url = URL.createObjectURL(new Blob([body + appendix + '\n'], {type: 'text/markdown;charset=utf-8'}));
    const link = element('a');
    link.href = url;
    link.download = (draftTopic.replace(/[\\/:*?"<>|]/g, '_').replace(/^[.]+/, '').slice(0, 80) || '知识库草稿') + '.md';
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };
})();
