import { FormEvent, PointerEvent, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Archive, Download, FileSearch, Pause, Play, RefreshCw } from 'lucide-react';

type Occurrence = { root_id: string; relative_path: string; member?: string; status: string };
type Inventory = {
  id: string; status: string; processed_paths?: number; error?: string;
  result?: { blobs: Record<string, Occurrence[]>; paths: Occurrence[]; members: Occurrence[];
    counts: { paths: number; unique_blobs: number; document_occurrences: number; archive_members: number } };
};
type Run = {
  id: string; status: string; revision: number;
  counts: { processed_pages: number; scheduled_pages: number; remaining_pages: number;
    works: number; editions: number; words?: number; excluded?: number; pending?: number;
    page_status: Record<string, number> };
  quality?: { status: string; blocked_reasons: string[]; policy_sha256: string; snapshot_id: string;
    evidence?: {missing_regions?: Array<{reference_codepoints: number}>};
    token_counts?: { source: number; accepted: number };
    packages?: Record<string, { tokens: number; loss_positions: number; bytes: number }> };
};
type RunListItem = Pick<Run, 'id' | 'status' | 'revision'> & {counts: {processed_pages: number}};
type Ref = { source_sha256: string; page_index: number; bbox: number[] | null; extraction_method: string };
type Unit = { unit_id: string; source_text: string; text: string; role: string; review_state: string;
  reason: string | null; refs: Ref[]; revision?: number };
type GoldUnit = {unit_id: string; refs: Ref[]; family_id: string};
type GoldPage = {source_sha256: string; page_index: number; family_id: string};
type ReviewBatch = {revision: number; decisions: number; replayed: boolean};
type PageIssue = {source_sha256: string; page_index: number; failures: [string, string][]; ocr_statuses: string[]};

const profiles = {
  clm_v1: 'Причинное моделирование (CLM)', mlm_v1: 'Маскирование токенов (MLM)',
  span_v1: 'Восстановление фрагментов', ru_norm_v1: 'Нормализация русского текста',
  correction_v1: 'Исправление текста', qa_v1: 'Вопросы и ответы',
};
const statuses: Record<string, string> = {
  ready: 'Готово', queued: 'В очереди', running: 'Обработка', pausing: 'Остановка после листа',
  paused: 'Пауза', cancelled: 'Отменено', reviewing: 'Сверка', validating: 'Проверка',
  blocked: 'Выпуск заблокирован', published: 'Опубликовано', failed: 'Ошибка',
};
const blockRoles: Record<string, string> = {
  prose: 'Обычный текст', heading: 'Заголовок', caption: 'Подпись', formula: 'Формула',
  table: 'Таблица', code: 'Код', exercise: 'Упражнение', problem: 'Задача', answer: 'Ответ',
  solution: 'Решение', rule: 'Правило', definition: 'Определение', theorem: 'Теорема',
  proof: 'Доказательство', example: 'Пример', remark: 'Замечание',
};
const button = 'rounded-lg bg-slate-800 px-3 py-2 text-sm text-slate-100 hover:bg-slate-700 disabled:opacity-40';

function randomRequestId(): string {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return crypto.randomUUID();
  }
  const bytes = new Uint8Array(16);
  crypto.getRandomValues(bytes);
  bytes[6] = (bytes[6] & 0x0f) | 0x40;
  bytes[8] = (bytes[8] & 0x3f) | 0x80;
  const hex = Array.from(bytes, b => b.toString(16).padStart(2, '0')).join('');
  return `${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20)}`;
}
const primary = 'rounded-lg bg-indigo-600 px-3 py-2 text-sm font-medium text-white hover:bg-indigo-500 disabled:opacity-40';
const field = 'rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100';
const card = 'rounded-xl border border-slate-800 bg-slate-900/50 p-5';

function changedText(original: string, updated: string) {
  const left = Array.from(original);
  const right = Array.from(updated);
  let prefix = 0;
  let suffix = 0;
  while (prefix < left.length && prefix < right.length && left[prefix] === right[prefix]) prefix++;
  while (suffix < left.length - prefix && suffix < right.length - prefix &&
    left[left.length - suffix - 1] === right[right.length - suffix - 1]) suffix++;
  return { before: left.slice(0, prefix).join(''), removed: left.slice(prefix, left.length - suffix).join(''),
    added: right.slice(prefix, right.length - suffix).join(''), after: left.slice(left.length - suffix).join('') };
}

function controlPageIndexes(value: string, pageLimit: number) {
  const numbers = value.trim().split(/[\s,]+/).filter(Boolean);
  const pages = numbers.map(Number);
  if (pages.length > 200 || new Set(pages).size !== pages.length ||
    numbers.some((number, index) => !/^\d+$/.test(number) || !Number.isSafeInteger(pages[index]) ||
      pages[index] < 1 || (pageLimit > 0 && pages[index] > pageLimit))) {
    throw new Error('Укажите до 200 разных номеров физических листов в пределах выбранной книги.');
  }
  return pages.map(number => number - 1);
}

function scanPoint(event: PointerEvent<HTMLImageElement>) {
  const bounds = event.currentTarget.getBoundingClientRect();
  const coordinate = (value: number, size: number) => Math.round(Math.max(0, Math.min(1, value / size)) * 1e6);
  return [coordinate(event.clientX - bounds.left, bounds.width), coordinate(event.clientY - bounds.top, bounds.height)];
}

export function TrainingCorpora() {
  const [token, setToken] = useState('');
  const [auth, setAuth] = useState('');
  const [roots, setRoots] = useState<Array<{id: string; available: boolean}>>([]);
  const [rootIds, setRootIds] = useState<string[]>([]);
  const [inventoryId, setInventoryId] = useState(() => sessionStorage.getItem('corpus-inventory') ?? '');
  const [inventory, setInventory] = useState<Inventory>();
  const [filter, setFilter] = useState('');
  const [duplicates, setDuplicates] = useState(false);
  const [selected, setSelected] = useState<Record<string, string>>({});
  const [controlPages, setControlPages] = useState<Record<string, string>>({});
  const [profile, setProfile] = useState<keyof typeof profiles>('clm_v1');
  const [windowSize, setWindowSize] = useState(512);
  const [vocabulary, setVocabulary] = useState(2048);
  const [pageLimit, setPageLimit] = useState(0);
  const [runs, setRuns] = useState<RunListItem[]>([]);
  const [currentRun, setCurrentRun] = useState<Run>();
  const [runId, setRunId] = useState(() => sessionStorage.getItem('corpus-run') ?? '');
  const [issues, setIssues] = useState<{items: Unit[]; total: number; revision: number}>();
  const [pages, setPages] = useState<{items: PageIssue[]; total: number; revision: number}>();
  const [pageIssue, setPageIssue] = useState<PageIssue>();
  const [offset, setOffset] = useState(0);
  const [criticalOnly, setCriticalOnly] = useState(false);
  const [unit, setUnit] = useState<Unit>();
  const [reviewText, setReviewText] = useState('');
  const [reviewer, setReviewer] = useState('');
  const [reason, setReason] = useState('');
  const [imageChecked, setImageChecked] = useState(false);
  const [gold, setGold] = useState<{items: GoldUnit[]; pages: GoldPage[]; total: number; revision: number}>();
  const [worksheet, setWorksheet] = useState<{body: unknown; preview: ReviewBatch}>();
  const [missingBox, setMissingBox] = useState<number[]>();
  const [reviewRole, setReviewRole] = useState('');
  const [reviewBox, setReviewBox] = useState<number[]>();
  const [drawingReviewBox, setDrawingReviewBox] = useState(false);
  const boxStart = useRef<number[]>(null);
  const [blind, setBlind] = useState(false);
  const [critical, setCritical] = useState('');
  const [scan, setScan] = useState('');
  const [examples, setExamples] = useState<unknown[]>([]);
  const [message, setMessage] = useState('');
  const [busy, setBusy] = useState(false);
  const issuesSeqRef = useRef(0);

  const api = useCallback(async <T,>(path: string, body?: unknown): Promise<T> => {
    const response = await fetch('/api/v1/corpora' + path, {
      method: body === undefined ? 'GET' : 'POST',
      headers: { 'X-KAE-Corpus-Token': auth, 'Content-Type': 'application/json' },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
    const raw = await response.text();
    let result: { detail?: unknown } | null = null;
    if (raw) {
      try {
        result = JSON.parse(raw) as { detail?: unknown };
      } catch {
        result = null;
      }
    }
    if (!response.ok) {
      const detail = result?.detail;
      const err = new Error(
        typeof detail === 'string'
          ? detail
          : detail !== undefined
            ? JSON.stringify(detail)
            : raw || `HTTP ${response.status}`,
      ) as Error & { status?: number };
      err.status = response.status;
      throw err;
    }
    return (result ?? {}) as T;
  }, [auth]);

  const work = (operation: () => Promise<void>) => {
    if (busy) return;
    setBusy(true);
    setMessage('');
    void operation()
      .catch(error => setMessage(String(error.message ?? error)))
      .finally(() => setBusy(false));
  };

  const refresh = useCallback(async () => {
    if (!auth) return;
    setRuns(await api<RunListItem[]>('/runs'));
    if (runId) setCurrentRun(await api<Run>('/runs/' + encodeURIComponent(runId)));
    if (inventoryId) setInventory(await api<Inventory>('/inventories/' + encodeURIComponent(inventoryId)));
  }, [auth, api, inventoryId, runId]);

  useEffect(() => {
    if (!auth) return;
    api<typeof roots>('/roots').then(items => {
      setRoots(items);
      setRootIds(items.filter(item => item.available).map(item => item.id));
    }).catch(error => setMessage(error.message));
  }, [auth, api]);

  useEffect(() => {
    if (!auth) return;
    let disposed = false;
    let timer: ReturnType<typeof setTimeout>;
    let stop = false;
    const read = async () => {
      try {
        await refresh();
      } catch (error) {
        if (!disposed) setMessage(String(error));
        const status = typeof error === 'object' && error !== null && 'status' in error
          ? (error as { status?: number }).status
          : undefined;
        if (status === 401 || status === 404) {
          stop = true;
        }
      } finally {
        if (!disposed && !stop) timer = setTimeout(() => void read(), 2500);
      }
    };
    void read();
    return () => { disposed = true; clearTimeout(timer); };
  }, [refresh, auth]);

  useEffect(() => {
    if (!unit || !runId || !unit.refs[0]) return;
    const controller = new AbortController();
    const ref = unit.refs[0];
    let url = '';
    setScan('');
    fetch('/api/v1/corpora/runs/' + encodeURIComponent(runId) + '/pages/' + encodeURIComponent(ref.source_sha256) + '/' + encodeURIComponent(String(ref.page_index)),
      { headers: { 'X-KAE-Corpus-Token': auth }, signal: controller.signal })
      .then(response => {
        if (!response.ok) throw new Error('Не удалось загрузить скан');
        return response.blob();
      }).then(blob => {
        if (!controller.signal.aborted) {
          url = URL.createObjectURL(blob);
          setScan(url);
        }
      }).catch(error => { if (!controller.signal.aborted) setMessage(error.message); });
    return () => {
      controller.abort();
      if (url) URL.revokeObjectURL(url);
    };
  }, [auth, runId, unit]);

  const blobs = useMemo(() => Object.entries(inventory?.result?.blobs ?? {}).filter(([, aliases]) =>
    (!duplicates || aliases.length > 1) && aliases.some(file =>
      (file.relative_path + (file.member ?? '')).toLocaleLowerCase().includes(filter.toLocaleLowerCase()))),
  [inventory, duplicates, filter]);
  const run = currentRun?.id === runId ? currentRun : undefined;
  const chooseRun = (id: string) => {
    setRunId(id);
    sessionStorage.setItem('corpus-run', id);
    setIssues(undefined);
    setPages(undefined);
    setPageIssue(undefined);
    setGold(undefined);
    setWorksheet(undefined);
    setMissingBox(undefined);
    setUnit(undefined);
    setBlind(false);
    setExamples([]);
    setOffset(0);
    setCriticalOnly(false);
  };
  const readIssues = async (at: number, onlyCritical = criticalOnly) => {
    const seq = ++issuesSeqRef.current;
    const data = await api<{items: Unit[]; total: number; revision: number}>(
      '/runs/' + encodeURIComponent(runId) + '/issues?limit=30&offset=' + at + '&critical_only=' + onlyCritical,
    );
    if (seq !== issuesSeqRef.current) return;
    setPages(undefined);
    setGold(undefined);
    setExamples([]);
    setUnit(undefined);
    setPageIssue(undefined);
    setIssues(data);
    setOffset(at);
    setCriticalOnly(onlyCritical);
  };
  const missingMode = blind && unit?.unit_id === '';
  const canEditStructure = Boolean(unit && !blind && !pageIssue);
  const originalBox = unit?.refs[0]?.bbox;
  const changedBox = canEditStructure && reviewBox && reviewBox.some((value, index) => value !== originalBox?.[index])
    ? reviewBox : undefined;
  const changedRole = canEditStructure && reviewRole !== unit?.role ? reviewRole : undefined;
  const structureChanged = Boolean(changedRole || changedBox);
  const canDrawBox = missingMode || (canEditStructure && drawingReviewBox);
  const shownBox = missingMode ? missingBox : changedBox ?? originalBox;
  const drawBox = (event: PointerEvent<HTMLImageElement>) => {
    if (!boxStart.current) return;
    const [x0, y0] = boxStart.current;
    const [x1, y1] = scanPoint(event);
    const box = [Math.min(x0, x1), Math.min(y0, y1), Math.max(x0, x1), Math.max(y0, y1)];
    if (missingMode) setMissingBox(box);
    else setReviewBox(box);
  };
  const reviewDecision = (action: 'accept' | 'correct' | 'exclude') => ({
    unit_id: unit?.unit_id, action, text: reviewText, reason, confirmed_against_image: imageChecked,
    ...(action === 'correct' ? {role: changedRole, bbox: changedBox} : {}),
  });
  const canCorrect = Boolean(reviewer.trim() && reason.trim() && imageChecked && reviewText.trim() &&
    !drawingReviewBox && (!changedBox || (changedBox[0] < changedBox[2] && changedBox[1] < changedBox[3])));
  const download = async (release: string) => {
    const response = await fetch('/api/v1/corpora/releases/' + encodeURIComponent(release) + '/download?scope=train-only',
      { headers: { 'X-KAE-Corpus-Token': auth } });
    if (!response.ok) throw new Error('Пакет недоступен');
    const out = URL.createObjectURL(await response.blob());
    const anchor = document.createElement('a');
    anchor.href = out;
    anchor.download = release + '-train-only.zip';
    anchor.click();
    const sum = response.headers.get('X-Content-SHA256');
    if (sum) setMessage('SHA-256 ' + sum);
    setTimeout(() => URL.revokeObjectURL(out), 1000);
  };

  return (
    <section className="h-full overflow-auto bg-slate-950 px-5 py-7 text-slate-100 md:px-9">
      <div className="mx-auto max-w-7xl space-y-5">
        <h1 className="flex items-center gap-3 text-2xl font-semibold"><Archive className="h-6 w-6 text-indigo-400" /> Корпуса</h1>
        <form className="flex flex-wrap items-end gap-3" onSubmit={(event: FormEvent) => {
          event.preventDefault();
          setAuth(token.trim());
          setMessage('');
        }}>
          <label className="grid gap-1 text-sm text-slate-300">Ключ доступа к корпусам
            <input type="password" autoComplete="off" className={field} value={token} onChange={event => setToken(event.target.value)} />
          </label>
          <button className={primary} disabled={!token.trim()}>Подключиться</button>
        </form>
        {message && <p role="status" className="break-all rounded-lg border border-slate-700 bg-slate-900 p-3 text-sm">{message}</p>}
        {auth && <>
          <div className="grid gap-5 xl:grid-cols-[3fr_2fr]">
            <section className={card}>
              <h2 className="mb-3 text-lg font-semibold">Исходные книги</h2>
              <div className="flex flex-wrap items-center gap-3">
                {roots.map(root => <label key={root.id} className="flex items-center gap-2 text-sm">
                  <input type="checkbox" disabled={!root.available} checked={rootIds.includes(root.id)} onChange={event =>
                    setRootIds(ids => event.target.checked ? [...ids, root.id] : ids.filter(id => id !== root.id))} />
                  {root.id}{!root.available && ' · недоступен'}
                </label>)}
                <button className={button} disabled={!rootIds.length} onClick={() => work(async () => {
                  const started = await api<{inventory_id: string}>('/inventories', {
                    request_id: randomRequestId(), roots: rootIds,
                    previous_inventory_id: inventory?.status === 'ready' ? inventory.id : null,
                  });
                  sessionStorage.setItem('corpus-inventory', started.inventory_id);
                  setInventoryId(started.inventory_id);
                  setSelected({});
                  setControlPages({});
                })}>Снять опись</button>
              </div>
              {inventory && <p className="my-3 text-sm text-slate-300">{statuses[inventory.status] ?? inventory.status}
                {inventory.result ? ' · ' + inventory.result.counts.paths + ' файлов · ' +
                  inventory.result.counts.unique_blobs + ' уникальных документов по байтам' :
                  ' · проверено файлов ' + (inventory.processed_paths ?? 0)} {inventory.error}</p>}
              {inventory?.result && <>
                <div className="flex flex-wrap gap-3">
                  <input aria-label="Поиск по названиям" className={field} placeholder="Поиск по названиям" value={filter} onChange={event => setFilter(event.target.value)} />
                  <label className="flex items-center gap-2 text-sm">
                    <input type="checkbox" checked={duplicates} onChange={event => setDuplicates(event.target.checked)} /> Только байтовые копии
                  </label>
                  <button className={button} onClick={() => setSelected(previous => ({
                    ...previous, ...Object.fromEntries(blobs.map(([sha, aliases]) => [sha, aliases[0].member ?? aliases[0].relative_path])),
                  }))}>Выбрать найденные</button>
                </div>
                <div className="mt-3 max-h-80 overflow-auto divide-y divide-slate-800">
                  {blobs.map(([sha, aliases]) => <div key={sha} className="py-2 text-sm">
                    <label className="flex gap-2"><input type="checkbox" checked={sha in selected}
                      onChange={event => setSelected(previous => {
                        const next = {...previous};
                        if (event.target.checked) next[sha] = aliases[0].member ?? aliases[0].relative_path;
                        else delete next[sha];
                        return next;
                      })} />
                      <span>{aliases[0].member ?? aliases[0].relative_path}</span></label>
                    {aliases.length > 1 && <details className="ml-6 mt-1 text-xs text-slate-400">
                      <summary>{aliases.length} путей</summary>
                      {aliases.map((file, i) => <p key={i}>{file.root_id} / {file.relative_path}{file.member && ' / ' + file.member}</p>)}
                    </details>}
                  </div>)}
                </div>
                <details className="mt-4 text-sm text-slate-300">
                  <summary>Диагностика входных файлов</summary>
                  {[...inventory.result.paths, ...inventory.result.members].filter(row => !['OK', 'DIRECTORY'].includes(row.status))
                    .map((row, i) => <p key={i}>{row.root_id} / {row.relative_path} {row.member} · {row.status}</p>)}
                </details>
              </>}
            </section>
            <section className={card}>
              <h2 className="mb-3 text-lg font-semibold">Новая сборка</h2>
              <div className="grid gap-3">
                <label className="grid gap-1 text-sm">Профиль
                  <select className={field} value={profile} onChange={event => setProfile(event.target.value as keyof typeof profiles)}>
                    {Object.entries(profiles).map(([key, label]) => <option key={key} value={key}>{label}</option>)}
                  </select>
                </label>
                <div className="grid grid-cols-2 gap-2">
                  <label className="grid gap-1 text-sm">Длина окна<input className={field} type="number" min={2} max={16384} value={windowSize} onChange={event => setWindowSize(+event.target.value)} /></label>
                  <label className="grid gap-1 text-sm">Размер словаря<input className={field} type="number" min={292} max={32000} value={vocabulary} onChange={event => setVocabulary(+event.target.value)} /></label>
                </div>
                <label className="grid gap-1 text-sm">Первые листы каждого тома (0 — весь том)
                  <input className={field} type="number" min={0} max={10000} value={pageLimit} onChange={event => setPageLimit(+event.target.value)} />
                </label>
                <details className="rounded border border-slate-800 p-2 text-sm">
                  <summary>Семейства выбранных изданий · {Object.keys(selected).length}</summary>
                  <div className="mt-2 grid max-h-56 gap-2 overflow-auto">
                    {Object.entries(selected).map(([sha, name]) => <div className="grid gap-1" key={sha}>
                      <label className="grid gap-1">
                        {inventory?.result?.blobs[sha]?.[0]?.relative_path}
                        <input aria-label="Семейство" className={field} value={name} onChange={event =>
                          setSelected(previous => ({...previous, [sha]: event.target.value}))} />
                      </label>
                      <label className="grid gap-1">Контрольные листы
                        <input className={field} value={controlPages[sha] ?? ''} placeholder="Номера через пробел или запятую"
                          onChange={event => setControlPages(previous => ({...previous, [sha]: event.target.value}))} />
                      </label>
                    </div>)}
                  </div>
                </details>
                <button className={primary} disabled={!Object.keys(selected).length || inventory?.status !== 'ready'} onClick={() => work(async () => {
                  const started = await api<{run_id: string}>('/runs', {
                    request_id: randomRequestId(), inventory_id: inventoryId, profile_id: profile,
                    window: windowSize, vocabulary_size: vocabulary,
                    selection: Object.entries(selected).map(([sha, family]) => ({
                      sha256: sha, family_id: (family.trim() || sha).slice(0, 120),
                      pages: pageLimit > 0 ? Array.from({length: pageLimit}, (_, index) => index) : null,
                      assessment_pages: controlPageIndexes(controlPages[sha] ?? '', pageLimit),
                    })),
                  });
                  chooseRun(started.run_id);
                  await refresh();
                })}>Обработать выбранные документы</button>
              </div>
            </section>
          </div>
          <section className={card}>
            <h2 className="mb-3 text-lg font-semibold">Сборки</h2>
            <select className={field} aria-label="Сборка" value={runId} onChange={event => chooseRun(event.target.value)}>
              <option value="">Выберите сборку</option>
              {runs.map(item => <option key={item.id} value={item.id}>
                {item.id.slice(0, 10)} · {statuses[item.status] ?? item.status} · {item.counts.processed_pages} листов
              </option>)}
            </select>
            {run && <>
              <div className="my-4 grid grid-cols-2 gap-3 text-sm md:grid-cols-4">
                {[['Этап', statuses[run.status] ?? run.status], ['Семейства / указанные издания', run.counts.works + ' / ' + run.counts.editions],
                  ['Обработано листов', run.counts.processed_pages], ['Осталось листов', run.counts.remaining_pages],
                  ['Извлечено слов', run.counts.words], ['Исключено блоков', run.counts.excluded],
                  ['Ожидают сверки', run.counts.pending], ['Токены train', run.quality?.packages?.['train-only']?.tokens],
                  ['Токены до очистки', run.quality?.token_counts?.source], ['Токены после очистки', run.quality?.token_counts?.accepted]]
                  .map(([label, value]) => <div key={label} className="rounded-lg bg-slate-950 p-3">
                    <p className="text-slate-400">{label}</p><strong>{value ?? 'ещё не измерено'}</strong>
                  </div>)}
              </div>
              <div className="flex flex-wrap gap-2">
                <button className={button} onClick={() => work(refresh)}><RefreshCw className="inline h-4 w-4" /> Обновить</button>
                {['queued', 'running'].includes(run.status) && <button className={button} disabled={busy}
                  onClick={() => work(async () => { await api('/runs/' + encodeURIComponent(runId) + '/pause', {}); await refresh(); })}><Pause className="inline h-4 w-4" /> Пауза</button>}
                {(['paused', 'failed'].includes(run.status) ||
                  (['reviewing', 'blocked'].includes(run.status) && Boolean(run.counts.page_status.failed))) &&
                  <button className={button} disabled={busy}
                  onClick={() => work(async () => { await api('/runs/' + encodeURIComponent(runId) + '/resume', {}); await refresh(); })}><Play className="inline h-4 w-4" /> Продолжить</button>}
                <button className={button} disabled={busy} onClick={() => work(() => readIssues(0, false))}><FileSearch className="inline h-4 w-4" /> Сверить блоки</button>
                <button className={button} disabled={busy} onClick={() => work(() => readIssues(0, true))}>Критические блоки для выпуска</button>
                <button className={button} disabled={busy} onClick={() => work(async () => {
                  setIssues(undefined);
                  setGold(undefined);
                  setExamples([]);
                  setUnit(undefined);
                  setPageIssue(undefined);
                  setPages(await api('/runs/' + encodeURIComponent(runId) + '/pages?status=failed'));
                })}>Листы с ошибками</button>
                <button className={button} disabled={busy} onClick={() => work(async () => {
                  setIssues(undefined);
                  setPages(undefined);
                  setExamples([]);
                  setUnit(undefined);
                  setPageIssue(undefined);
                  setGold(await api('/runs/' + encodeURIComponent(runId) + '/assessment'));
                })}>Независимая сверка</button>
                <button className={button} disabled={busy} onClick={() => work(async () => {
                  setIssues(undefined);
                  setPages(undefined);
                  setGold(undefined);
                  setUnit(undefined);
                  setPageIssue(undefined);
                  setExamples((await api<{items: unknown[]}>('/runs/' + encodeURIComponent(runId) + '/examples')).items);
                })}>Обучающие примеры</button>
                {['reviewing', 'blocked', 'ready'].includes(run.status) && <button className={primary} disabled={busy} onClick={() => work(async () => {
                  await api('/runs/' + encodeURIComponent(runId) + '/validate', {}); await refresh();
                })}>Проверить выпуск</button>}
                {run.status === 'ready' && run.quality && <button className={primary} disabled={busy} onClick={() => work(async () => {
                  const released = await api<{release_id: string}>('/runs/' + encodeURIComponent(runId) + '/releases', {
                    expected_revision: run.revision, snapshot_id: run.quality?.snapshot_id, policy_sha256: run.quality?.policy_sha256,
                  });
                  await download(released.release_id); await refresh();
                })}><Download className="inline h-4 w-4" /> Выпустить и скачать train</button>}
                {run.status === 'published' && run.quality && <button className={primary}
                  onClick={() => work(() => download(run.quality!.snapshot_id))}>Скачать train</button>}
              </div>
              {run.quality?.blocked_reasons.length ? <p className="mt-3 text-sm text-amber-300">{run.quality.blocked_reasons.join(' · ')}</p> : null}
              {!!run.quality?.evidence?.missing_regions?.length && <p className="mt-3 text-sm text-amber-300">
                Пропуски OCR в эталоне · {run.quality.evidence.missing_regions.length} областей,
                {' '}{run.quality.evidence.missing_regions.reduce((n, entry) => n + entry.reference_codepoints, 0)} символов
              </p>}
              <div className="mt-4 flex flex-wrap items-center gap-3">
                <label className="grid gap-1 text-sm">Файл решений сверки
                  <input type="file" accept=".json,application/json" onChange={event => {
                    const file = event.currentTarget.files?.[0];
                    event.currentTarget.value = '';
                    setWorksheet(undefined);
                    if (file) work(async () => {
                      const body: unknown = JSON.parse(await file.text());
                      const preview = await api<ReviewBatch>('/runs/' + encodeURIComponent(run.id) + '/review-batch?preview=true', body);
                      setWorksheet({body, preview});
                    });
                  }} />
                </label>
                {worksheet && <span className="text-sm">
                  {worksheet.preview.replayed ? 'Решения уже применены' : `Проверено решений: ${worksheet.preview.decisions}`}
                </span>}
                {worksheet && !worksheet.preview.replayed && <button className={button} disabled={busy} onClick={() => work(async () => {
                  const applied = await api<ReviewBatch>('/runs/' + encodeURIComponent(run.id) + '/review-batch', worksheet.body);
                  setWorksheet(undefined); setIssues(undefined); setPages(undefined); setGold(undefined);
                  setUnit(undefined); setPageIssue(undefined);
                  await refresh();
                  setMessage(applied.replayed ? 'Решения уже применены' : `Сохранено решений: ${applied.decisions}`);
                })}>Применить решения</button>}
              </div>
            </>}
          </section>
          {issues && <section className={card}>
            <h2 className="mb-2 text-lg font-semibold">Блоки на сверку</h2>
            <div className="max-h-60 divide-y divide-slate-800 overflow-auto">
              {issues.items.map(row => <button key={row.unit_id} className="block w-full p-2 text-left text-sm hover:bg-slate-800"
                onClick={() => {
                  setPageIssue(undefined); setBlind(false); setUnit({...row, revision: issues.revision});
                  setReviewText(row.text); setReviewRole(row.role); setReviewBox(undefined);
                  setDrawingReviewBox(false); setImageChecked(false);
                }}>
                <span className="mr-2 text-indigo-300">Лист {(row.refs[0]?.page_index ?? 0) + 1}</span>
                {row.reason ?? row.review_state} · {row.source_text.slice(0, 160)}
              </button>)}
            </div>
            <div className="mt-2 flex gap-2 text-sm">
              <button className={button} disabled={busy || !offset} onClick={() => work(() => readIssues(Math.max(0, offset - 30)))}>Назад</button>
              <button className={button} disabled={busy || offset + 30 >= issues.total} onClick={() => work(() => readIssues(offset + 30))}>Далее</button>
              <span className="self-center text-slate-400">Всего {issues.total}</span>
            </div>
          </section>}
          {pages && <section className={card}>
            <h2 className="mb-2 text-lg font-semibold">Листы с ошибками · {pages.total}</h2>
            {pages.items.map(row => <button key={row.source_sha256 + ':' + row.page_index}
              className="block w-full p-2 text-left text-sm hover:bg-slate-800"
              onClick={() => {
                setPageIssue(row); setBlind(false); setReviewText(''); setImageChecked(false);
                setUnit({unit_id: '', source_text: '', text: '', role: '', reason: null,
                  review_state: 'pending', revision: pages.revision,
                  refs: [{source_sha256: row.source_sha256, page_index: row.page_index, bbox: null, extraction_method: ''}]});
              }}>
              Лист {row.page_index + 1} · {row.failures.map(([stage]) => stage).join(', ') || row.ocr_statuses.join(', ')}
            </button>)}
          </section>}
          {gold && <section className={card}>
            <h2 className="mb-2 text-lg font-semibold">Независимая сверка · {gold.total} фрагментов</h2>
            <label className="mb-3 grid gap-1 text-sm">Текст, пропущенный OCR
              <select className={field} value="" onChange={event => {
                const page = (gold.pages ?? [])[Number(event.target.value)];
                if (!page) return;
                setPageIssue(undefined); setBlind(true); setMissingBox(undefined); setReviewText('');
                setImageChecked(false); setCritical('');
                setUnit({unit_id: '', source_text: '', text: '', role: '', reason: null, review_state: 'pending',
                  revision: gold.revision, refs: [{...page, bbox: null, extraction_method: ''}]});
              }}>
                <option value="">Выберите контрольный лист</option>
                {(gold.pages ?? []).map((page, index) => <option key={page.source_sha256 + ':' + page.page_index}
                  value={index}>{page.family_id} · лист {page.page_index + 1}</option>)}
              </select>
            </label>
            <div className="max-h-60 divide-y divide-slate-800 overflow-auto">
              {gold.items.map(row => <button key={row.unit_id} className="block w-full p-2 text-left text-sm hover:bg-slate-800"
                onClick={() => { setPageIssue(undefined); setBlind(true); setUnit({...row, text: '', source_text: '', role: '', reason: null,
                  review_state: 'pending', revision: gold.revision}); setReviewText(''); setImageChecked(false); setCritical(''); }}>
                {row.family_id} · лист {(row.refs[0]?.page_index ?? 0) + 1}
              </button>)}
            </div>
          </section>}
          {unit && <section className={card}>
            <h2 className="mb-3 text-lg font-semibold">Сверка листа {(unit.refs[0]?.page_index ?? 0) + 1}</h2>
            <div className="grid gap-4 md:grid-cols-2">
              <div>{scan && <div className="relative inline-block max-w-full">
                <img src={scan} alt="Изображение исходного листа" draggable={false}
                  className={'block max-h-[65vh] max-w-full' + (canDrawBox ? ' cursor-crosshair touch-none' : '')}
                  onPointerDown={event => {
                    if (!canDrawBox || event.button !== 0 || !event.isPrimary) return;
                    event.currentTarget.setPointerCapture(event.pointerId);
                    boxStart.current = scanPoint(event);
                    setImageChecked(false);
                    drawBox(event);
                  }}
                  onPointerMove={drawBox}
                  onPointerUp={event => {
                    if (!boxStart.current) return;
                    drawBox(event); boxStart.current = null; setDrawingReviewBox(false);
                  }}
                  onPointerCancel={() => {
                    boxStart.current = null; setMissingBox(undefined); setReviewBox(undefined); setDrawingReviewBox(false);
                  }} />
                {(changedBox ? [originalBox, shownBox] : [shownBox]).map((box, index) => box &&
                  <span key={index} data-review-box={changedBox && index === 0 ? 'original' : 'current'}
                    className={'pointer-events-none absolute border-2 ' +
                      (changedBox && index === 0 ? 'border-dashed border-amber-400' : 'border-indigo-500 bg-indigo-500/15')}
                    style={{left: box[0] / 10000 + '%', top: box[1] / 10000 + '%',
                      width: (box[2] - box[0]) / 10000 + '%', height: (box[3] - box[1]) / 10000 + '%'}} />)}
              </div>}</div>
              <div className="grid content-start gap-3">
                {missingMode && <p className="text-sm text-slate-300">Выделите пропуск рамкой на скане и перепишите текст.</p>}
                {pageIssue && <p className="text-sm text-amber-300">
                  {pageIssue.failures.length ? pageIssue.failures.map(([stage, detail]) => stage + ' · ' + detail).join('\n') :
                    pageIssue.ocr_statuses.some(status => status === 'unavailable' || status === 'error') ?
                      'Движок OCR завершился ошибкой. Повторите обработку листа.' :
                      'OCR не извлёк текст. Сверьте весь лист с изображением.'}
                </p>}
                {!blind && !pageIssue && <pre className="whitespace-pre-wrap rounded bg-slate-950 p-3 text-sm">{unit.source_text}</pre>}
                {canEditStructure && <>
                  <label className="grid gap-1 text-sm">Тип блока
                    <select className={field} value={reviewRole} onChange={event => {
                      setReviewRole(event.target.value); setImageChecked(false);
                    }}>
                      {!Object.hasOwn(blockRoles, unit.role) && <option value={unit.role}>{unit.role}</option>}
                      {Object.entries(blockRoles).map(([value, label]) => <option key={value} value={value}>{label}</option>)}
                    </select>
                  </label>
                  <div className="flex flex-wrap gap-2">
                    <button className={button} disabled={!scan || drawingReviewBox} onClick={() => {
                      setDrawingReviewBox(true); setImageChecked(false);
                    }}>Выделить новые границы</button>
                    {(drawingReviewBox || changedBox) && <button className={button} onClick={() => {
                      boxStart.current = null; setDrawingReviewBox(false); setReviewBox(undefined); setImageChecked(false);
                    }}>Вернуть исходные границы</button>}
                  </div>
                  {drawingReviewBox && <p className="text-sm text-slate-300">Протяните рамку от одного угла блока до другого.</p>}
                </>}
                {!pageIssue && <label className="grid gap-1 text-sm">Проверенный текст<textarea className={field} rows={7} value={reviewText} onChange={e => setReviewText(e.target.value)} /></label>}
                {!blind && unit.source_text !== reviewText && (() => {
                  const diff = changedText(unit.source_text, reviewText);
                  return <pre aria-label="Различия" className="whitespace-pre-wrap rounded bg-slate-950 p-3 text-sm">
                    {diff.before}<del className="bg-red-900/60 text-red-200">{diff.removed}</del>
                    <ins className="bg-emerald-900/60 text-emerald-200">{diff.added}</ins>{diff.after}
                  </pre>;
                })()}
                <input className={field} placeholder="Рецензент" value={reviewer} onChange={e => setReviewer(e.target.value)} />
                {!blind && <input className={field} placeholder="Основание решения" value={reason} onChange={e => setReason(e.target.value)} />}
                {blind && <label className="grid gap-1 text-sm">Критический тип
                  <select className={field} value={critical} onChange={e => setCritical(e.target.value)}>
                    <option value="">Обычный текст</option><option value="numbers">Числа и единицы</option>
                    <option value="formula">Формулы</option><option value="orthography">Орфография и пропуски</option>
                    <option value="negation">Отрицания и ответы</option><option value="layout">Порядок и рисунки</option>
                  </select>
                </label>}
                <label className="text-sm"><input type="checkbox" checked={imageChecked} onChange={e => setImageChecked(e.target.checked)} /> Сверено с изображением</label>
                <div className="flex flex-wrap gap-2">
                  {structureChanged && <button className={button} disabled={!canCorrect} onClick={() => work(async () => {
                    const preview = await api<ReviewBatch>('/runs/' + runId + '/review-batch?preview=true', {
                      run_id: runId, source_revision: unit.revision, reviewer, reviews: [reviewDecision('correct')],
                    });
                    setMessage('Предпросмотр правки прошёл. Сохранённая ревизия ' + (preview.revision - 1) + '.');
                  })}>Предпросмотр правки</button>}
                  {pageIssue ? (['blank', 'visual_only'] as const).map(disposition =>
                    <button key={disposition} className={button}
                      disabled={!!pageIssue.failures.length ||
                        !pageIssue.ocr_statuses.includes('unreadable') ||
                        pageIssue.ocr_statuses.some(status => status !== 'blank' && status !== 'unreadable') ||
                        !reviewer.trim() || !reason.trim() || !imageChecked}
                      onClick={() => work(async () => {
                        await api('/runs/' + encodeURIComponent(runId) + '/pages/' + encodeURIComponent(pageIssue.source_sha256) + '/' + encodeURIComponent(String(pageIssue.page_index)) + '/review',
                          {expected_revision: unit.revision, disposition, reviewer, reason, confirmed_against_image: true});
                        setUnit(undefined); setPageIssue(undefined);
                        setPages(await api('/runs/' + encodeURIComponent(runId) + '/pages?status=failed')); await refresh();
                      })}>{disposition === 'blank' ? 'Пустой лист' : 'Только изображение'}</button>) : blind ?
                    <button className={primary} disabled={busy || !reviewer.trim() || !imageChecked ||
                      (missingMode && (!reviewText.trim() || !missingBox ||
                        missingBox[0] === missingBox[2] || missingBox[1] === missingBox[3]))}
                    onClick={() => work(async () => {
                      const body = {expected_revision: unit.revision, text: reviewText, reviewer, critical_kind: critical || null};
                      if (missingMode) {
                        const {source_sha256, page_index} = unit.refs[0];
                        await api('/runs/' + encodeURIComponent(runId) + '/gold/regions',
                          {...body, source_sha256, page_index, bbox: missingBox, confirmed_against_image: true});
                        setMissingBox(undefined);
                      } else {
                        await api('/runs/' + encodeURIComponent(runId) + '/gold', {...body, unit_id: unit.unit_id, critical_exact: imageChecked});
                      }
                      setUnit(undefined); setGold(await api('/runs/' + encodeURIComponent(runId) + '/assessment')); await refresh();
                    })}>{missingMode ? 'Сохранить пропуск OCR' : 'Сохранить эталон'}</button> : (['accept', 'correct', 'exclude'] as const).map(action =>
                    <button key={action} className={button} disabled={busy || (action === 'correct' ? !canCorrect :
                      structureChanged || drawingReviewBox || !reviewer.trim() || !reason.trim() || (action !== 'exclude' && !imageChecked))}
                      onClick={() => work(async () => {
                        await api('/runs/' + encodeURIComponent(runId) + '/reviews', {...reviewDecision(action), expected_revision: unit.revision, reviewer});
                        setUnit(undefined); await readIssues(offset); await refresh();
                      })}>{({accept: 'Подтвердить', correct: 'Исправить', exclude: 'Исключить'})[action]}</button>)}
                </div>
              </div>
            </div>
          </section>}
          {examples.length > 0 && <section className={card}>
            <h2 className="mb-2 text-lg font-semibold">Примеры из train</h2>
            <pre className="max-h-96 overflow-auto whitespace-pre-wrap text-sm">{JSON.stringify(examples, null, 2)}</pre>
          </section>}
        </>}
      </div>
    </section>
  );
}
