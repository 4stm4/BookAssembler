// Browser smoke for the deployed, isolated BookAssembler corpus workspace.
import {spawn} from 'node:child_process';
import {createHash} from 'node:crypto';
import {mkdtemp, readFile, readdir, rm, writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {setTimeout} from 'node:timers/promises';

const [url, chrome, runId, screenshot] = process.argv.slice(2);
if (!url || !chrome || !runId || !screenshot || !process.env.KAE_BROWSER_TOKEN_FILE) {
  throw new Error('Usage: KAE_BROWSER_TOKEN_FILE=... node tests/browser/rfc0023.mjs URL CHROME RUN_ID SCREENSHOT');
}
const token = (await readFile(process.env.KAE_BROWSER_TOKEN_FILE, 'utf8')).trim();
const profile = await mkdtemp(join(tmpdir(), 'kae-corpus-browser-'));
const child = spawn(chrome, ['--headless', '--disable-gpu', '--no-first-run', '--remote-debugging-port=0',
  '--window-size=1440,1050', '--user-data-dir=' + profile, 'about:blank'], {stdio: 'ignore'});
let socket;
const wait = async (operation, label) => {
  const deadline = Date.now() + 20000;
  while (Date.now() < deadline) {
    try {
      const result = await operation();
      if (result) return result;
    } catch {
      // Navigation and application startup can replace the current context.
    }
    await setTimeout(150);
  }
  throw new Error('Timed out: ' + label);
};
try {
  const port = await wait(async () => (await readFile(join(profile, 'DevToolsActivePort'), 'utf8')).split('\n')[0],
    'Chrome debugger');
  const target = await wait(async () => {
    const tabs = await (await fetch('http://127.0.0.1:' + port + '/json/list')).json();
    return tabs.find(tab => tab.type === 'page');
  }, 'browser tab');
  socket = new WebSocket(target.webSocketDebuggerUrl);
  await new Promise((resolve, reject) => {
    socket.addEventListener('open', resolve, {once: true});
    socket.addEventListener('error', reject, {once: true});
  });
  let count = 0;
  const pending = new Map();
  socket.addEventListener('message', event => {
    const reply = JSON.parse(event.data);
    const waiter = pending.get(reply.id);
    if (waiter) {
      pending.delete(reply.id);
      if (reply.error) waiter.reject(new Error(reply.error.message));
      else waiter.resolve(reply.result);
    }
  });
  const call = (method, params = {}) => new Promise((resolve, reject) => {
    const id = ++count;
    pending.set(id, {resolve, reject});
    socket.send(JSON.stringify({id, method, params}));
  });
  const js = async expression => {
    const result = await call('Runtime.evaluate', {expression, returnByValue: true, awaitPromise: true});
    if (result.exceptionDetails) throw new Error('Browser evaluation failed');
    return result.result.value;
  };
  const click = label => js('Array.from(document.querySelectorAll("button")).find(b => b.textContent.trim() === '+
    JSON.stringify(label)+')?.click()');
  const present = text => js('document.body.innerText.includes('+ JSON.stringify(text) +')');
  const knownInventory = process.env.KAE_BROWSER_INVENTORY_ID;
  const exerciseRelease = process.env.KAE_BROWSER_SYNTHETIC_RELEASE === '1';
  const outcomes = ['operator_login', 'corpus_navigation', 'persisted_run', 'progress_after_reload',
    'review_list', 'source_scan'];
  const load = async () => {
    await wait(() => present('Корпуса'), 'navigation');
    if (knownInventory) await js('sessionStorage.setItem("corpus-inventory",'+JSON.stringify(knownInventory)+')');
    await click('Корпуса');
    await wait(() => present('Ключ доступа к корпусам'), 'corpora view');
    await js('document.querySelector("main input[type=password]").focus()');
    await call('Input.insertText', {text: token});
    await wait(() => js('Array.from(document.querySelectorAll("main button")).some('+
      'b => b.textContent.trim() === "Подключиться" && !b.disabled)'), 'operator token entered');
    await click('Подключиться');
    await wait(async () => (await present('Исходные книги')) && js('Boolean(document.querySelector("main input[type=checkbox]"))'),
      'operator authenticated');
    await wait(() => js('Boolean(Array.from(document.querySelectorAll(\'select[aria-label="Сборка"] option\')).find('+
      'option => option.value === '+JSON.stringify(runId)+'))'), 'recorded run in list');
    await js('(()=>{const s=document.querySelector(\'select[aria-label="Сборка"]\');'+
      'Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype,"value").set.call(s,'+JSON.stringify(runId)+');'+
      's.dispatchEvent(new Event("change",{bubbles:true}));})()');
    await wait(() => present('Обработано листов'), 'run progress');
    if (knownInventory) await wait(() => present('уникальных документов по байтам'), 'saved inventory');
  };
  await call('Page.enable');
  await call('Page.navigate', {url});
  await load();
  const beforeReload = await js('performance.timeOrigin');
  await call('Page.reload');
  await wait(() => js('document.readyState === "complete" && performance.timeOrigin !== ' +
    JSON.stringify(beforeReload)), 'new document after reload');
  await load();
  const screenshotData = await call('Page.captureScreenshot', {format: 'png', captureBeyondViewport: false});
  await writeFile(screenshot, Buffer.from(screenshotData.data, 'base64'));
  await wait(() => present('Сверить блоки'), 'review action');
  await click('Сверить блоки');
  await wait(() => present('Блоки на сверку'), 'review list');
  await wait(() => js('Boolean(Array.from(document.querySelectorAll("button")).find(b => /Лист \\d+/.test(b.innerText)))'),
    'review rows');
  await js('(()=>{const rows=Array.from(document.querySelectorAll("button")).filter(b=>/Лист \\d+/.test(b.innerText));'+
    '(rows.find(b=>b.innerText.length>55)||rows[0])?.click()})()');
  await wait(() => js('Boolean(document.querySelector(\'img[alt="Изображение исходного листа"]\')?.naturalWidth)'),
    'source scan');
  await js('Array.from(document.querySelectorAll("h2")).find(h => h.textContent.startsWith("Сверка листа"))?.scrollIntoView()');
  const reviewScreenshot = screenshot.replace(/\.png$/, '-review.png');
  const reviewData = await call('Page.captureScreenshot', {format: 'png', captureBeyondViewport: false});
  await writeFile(reviewScreenshot, Buffer.from(reviewData.data, 'base64'));
  if (exerciseRelease) {
    const api = (path, body) => js(`(async () => {
      const response = await fetch('/api/v1/corpora' + ${JSON.stringify(path)}, {
        method: ${JSON.stringify(body === undefined ? 'GET' : 'POST')},
        headers: {'X-KAE-Corpus-Token': ${JSON.stringify(token)}, 'Content-Type': 'application/json'},
        body: ${JSON.stringify(body === undefined ? undefined : JSON.stringify(body))},
      });
      if (!response.ok) throw new Error('Fixture API response ' + response.status);
      return response.json();
    })()`);
    const edit = (selector, value) => js(`(() => {
      const input = document.querySelector(${JSON.stringify(selector)});
      const proto = input instanceof HTMLTextAreaElement ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
      Object.getOwnPropertyDescriptor(proto, 'value').set.call(input, ${JSON.stringify(value)});
      input.dispatchEvent(new Event('input', {bubbles: true}));
    })()`);
    const route = '/runs/' + runId;
    const state = await api(route);
    if (!['published', 'reviewing'].includes(state.status) || state.config.request_id !== 'release-workers-1') {
      throw new Error('Expected a settled synthetic fixture');
    }

    await click('Выбрать найденные');
    await js('Array.from(document.querySelectorAll("details")).find(d => d.textContent.includes("Семейства выбранных изданий")).open = true');
    const controlInputs = await js('document.querySelectorAll(\'input[placeholder="Номера через пробел или запятую"]\').length');
    if (controlInputs !== 3) throw new Error('Expected three synthetic documents selected');
    await edit('input[placeholder="Номера через пробел или запятую"]', '1 3 6');
    await click('Обработать выбранные документы');
    const newRun = await wait(() => js(`(() => {
      const id = sessionStorage.getItem('corpus-run');
      return id !== ${JSON.stringify(runId)} && id;
    })()`), 'new run created in browser');
    const created = await wait(() => api('/runs/' + newRun), 'saved browser selection');
    if (!created.config.selection.some(entry => JSON.stringify(entry.assessment_pages) === '[0,2,5]')) {
      throw new Error('Control page selection did not survive create');
    }
    await call('Page.reload');
    await wait(() => js('document.readyState === "complete"'), 'reloaded after browser creation');
    await load();

    const listed = await api(route + '/issues?limit=200');
    const original = listed.items.find(row => row.text.startsWith('B field guide to ferns')) ??
      listed.items.find(row => row.text.startsWith('A field guide to ferns'));
    if (!original) throw new Error('Synthetic source row not found');
    const originalText = 'A' + original.text.slice(1);
    const erroneous = 'B' + original.text.slice(1);
    let revision = listed.revision;
    if (original.text !== erroneous) {
      const injected = await api(route + '/reviews', {
        unit_id: original.unit_id, expected_revision: revision, action: 'correct', text: erroneous,
        reviewer: 'fixture-injector', reason: 'Synthetic OCR fault', confirmed_against_image: true,
      });
      revision = injected.revision;
    }
    await click('Сверить блоки');
    const openText = text => js(`Array.from(document.querySelectorAll('button')).find(
      b => b.innerText.includes(${JSON.stringify(text)}) && b.innerText.startsWith('Лист '))?.click()`);
    const sourcePreview = original.source_text.slice(0, 100);
    for (let i = 0; i < 4; i++) {
      await wait(() => present('Блоки на сверку'), 'review pages');
      if (await present(sourcePreview)) break;
      await click('Далее');
      await setTimeout(350);
    }
    await wait(() => present(sourcePreview), 'source of synthetic fault visible');
    await openText(sourcePreview);
    await wait(() => js('Boolean(document.querySelector(\'img[alt="Изображение исходного листа"]\')?.naturalWidth)'),
      'source scan for manual correction');
    if (!await js('Boolean(document.querySelector(\'[aria-label="Различия"] ins\'))')) {
      throw new Error('Reviewer should see the synthetic change against the source');
    }
    await edit('textarea', originalText);
    await edit('input[placeholder="Рецензент"]', 'fixture-browser');
    await edit('input[placeholder="Основание решения"]', 'Synthetic scan verified in browser');
    await js('Array.from(document.querySelectorAll("label")).find(l => l.textContent.trim() === "Сверено с изображением").querySelector("input").click()');
    await click('Исправить');
    await wait(async () => (await api(route)).revision === revision + 1, 'saved browser correction');
    await click('Проверить выпуск');
    await wait(() => present('Выпустить и скачать train'), 'validated browser correction');
    await call('Browser.setDownloadBehavior', {behavior: 'allow', downloadPath: profile});
    await click('Выпустить и скачать train');
    const file = await wait(async () => (await readdir(profile)).find(name => name.endsWith('-train-only.zip')),
      'train ZIP downloaded');
    const checksum = createHash('sha256').update(await readFile(join(profile, file))).digest('hex');
    await wait(() => present('SHA-256 ' + checksum), 'displayed hash equals downloaded bytes');
    const release = (await api(route)).quality.snapshot_id;
    const statuses = await js(`(async () => Promise.all(['validation','evaluator'].map(async scope => (await fetch(
      '/api/v1/corpora/releases/' + ${JSON.stringify(release)} + '/download?scope=' + scope,
      {headers: {'X-KAE-Corpus-Token': 'test-corpus-trainer'}})).status)))()`);
    if (statuses.some(status => status !== 403)) throw new Error('Training role saw closed packages');
    outcomes.push('create_with_frozen_control_pages', 'source_diff', 'correct_in_browser', 'revalidate',
      'download_verified_sha256', 'closed_packages_forbidden');
  }
  console.log(JSON.stringify({checked: outcomes, screenshot, reviewScreenshot}));
} finally {
  socket?.close();
  child.kill();
  await setTimeout(250);
  await rm(profile, {recursive: true, force: true});
}
