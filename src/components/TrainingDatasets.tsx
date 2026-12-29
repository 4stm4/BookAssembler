import React, { useEffect, useState } from 'react';
import { BookOpen, Download, Play, Plus, Square, Trash2 } from 'lucide-react';
import kaeApi from '../api/client';
import { sftApi, type Dataset, type DatasetConfig, type Example, type Review, type Section, type SourceSelection, type Split, type TaskType } from '../api/sft';

const labels: Record<TaskType, string> = {
  explain: 'Объяснение', distinguish: 'Различение', apply_rule: 'Применение',
  example_counterexample: 'Пример и контрпример', insufficient_information: 'Недостаточно сведений',
};
const statuses: Record<string, string> = {
  prepared: 'Готов к запуску', queued: 'В очереди', running: 'Генерация', completed: 'Готов к проверке',
  failed: 'Ошибка', cancelled: 'Остановлен', candidate: 'Кандидат', needs_review: 'На проверке',
  accepted: 'Принят', rejected: 'Отклонён',
};
const splits: Split[] = ['train', 'valid', 'test'];
const box = 'rounded-xl border border-slate-800 bg-slate-900/60 p-4';
const field = 'w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100';
const button = 'inline-flex items-center gap-2 rounded-lg border border-slate-700 px-3 py-2 text-sm hover:bg-slate-800 disabled:opacity-40';
const primary = `${button} border-indigo-500/70 bg-indigo-600 text-white hover:bg-indigo-500`;
type Imported = { job_id: string; title: string; source_uri: string; status: string };
const blankSource = (id = ''): SourceSelection => ({ document_id: id, section_ids: [], first_page: null, last_page: null });

function ReviewPanel({ example, save }: { example: Example; save: (review: Review) => Promise<void> }) {
  const [input, setInput] = useState(example.input ?? '');
  const [target, setTarget] = useState(example.target ?? '');
  const [name, setName] = useState('');
  const [basis, setBasis] = useState('');
  const [checks, setChecks] = useState([false, false, false]);
  const [busy, setBusy] = useState(false);
  const send = async (decision: Review['decision']) => {
    setBusy(true);
    try {
      await save({ decision, reviewer: name.trim(), basis: basis.trim(), verified_extraction: checks[0],
        verified_source: checks[1], verified_answer: checks[2],
        ...(input !== example.input ? { input } : {}), ...(target !== example.target ? { target } : {}) });
    } finally { setBusy(false); }
  };
  const ready = !busy && name.trim().length >= 2 && basis.trim().length >= 8;
  return <div className="space-y-3 border-t border-slate-800 pt-3">
    <label className="block text-xs">Условие<textarea className={field} rows={4} value={input} onChange={e => setInput(e.target.value)} /></label>
    <label className="block text-xs">Ответ<textarea className={field} rows={3} value={target} onChange={e => setTarget(e.target.value)} /></label>
    <div className="grid gap-2 sm:grid-cols-2">
      <label className="text-xs">Кто проверил<input className={field} value={name} onChange={e => setName(e.target.value)} /></label>
      <label className="text-xs">Основание решения<input className={field} value={basis} onChange={e => setBasis(e.target.value)} /></label>
    </div>
    <div className="flex flex-wrap gap-3 text-xs text-slate-300">
      {['Извлечение сверено', 'Источник подтверждает', 'Ответ проверен'].map((label, idx) =>
        <label key={label} className="flex items-center gap-1"><input type="checkbox" checked={checks[idx]} onChange={e => setChecks(prev => prev.map((v, i) => i === idx ? e.target.checked : v))} />{label}</label>)}
    </div>
    <div className="flex flex-wrap gap-2">
      <button className={primary} disabled={!ready || !checks.every(Boolean)} onClick={() => void send('accepted')}>Принять</button>
      <button className={button} disabled={!ready} onClick={() => void send('needs_review')}>Сохранить на проверке</button>
      <button className={button} disabled={!ready} onClick={() => void send('rejected')}>Отклонить</button>
    </div>
  </div>;
}

export function TrainingDatasets({ documentId }: { documentId: string | null }) {
  const [documents, setDocuments] = useState<Imported[]>([]);
  const [sections, setSections] = useState<Record<string, Section[]>>({});
  const [models, setModels] = useState<string[]>([]);
  const [config, setConfig] = useState<DatasetConfig>({
    sources: [blankSource(documentId ?? '')], objective: '', task_types: Object.keys(labels) as TaskType[],
    language: 'ru', model: '', profile: null, seed: 42, split_sizes: { train: 30, valid: 10, test: 20 },
    material_limit: 6, candidates_per_unit: 2, temperature: .2, max_tokens: 1600,
  });
  const [runs, setRuns] = useState<Dataset[]>([]);
  const [run, setRun] = useState<Dataset>();
  const [examples, setExamples] = useState<Example[]>([]);
  const [errors, setErrors] = useState<Record<string, string>>({});
  const [split, setSplit] = useState<Split>('train');
  const [selected, setSelected] = useState<string>();
  const [message, setMessage] = useState('');
  const [busy, setBusy] = useState(false);
  const active = run?.status === 'queued' || run?.status === 'running' || run?.status === 'pausing';
  const change = (patch: Partial<DatasetConfig>) => setConfig(prev => ({ ...prev, ...patch }));
  const errorMessage = (error: unknown) => error instanceof Error ? error.message : String(error);

  const selectedRunRef = React.useRef<string | undefined>(undefined);
  selectedRunRef.current = run?.id;
  const inflightSectionsRef = React.useRef<Set<string>>(new Set());

  useEffect(() => {
    void Promise.all([kaeApi.listDocuments(), sftApi.models(), sftApi.list()]).then(([docs, providers, list]) => {
      setDocuments(docs.filter((d: Imported) => d.status === 'COMPLETED' && (d.source_uri ?? '').toLowerCase().endsWith('.pdf')));
      setModels(providers.models);
      setConfig(prev => ({ ...prev, model: prev.model || providers.models.find(m => m.toLowerCase().startsWith('gemma')) || providers.models[0] || '' }));
      setRuns(list.datasets);
    }).catch(error => setMessage(errorMessage(error)));
  }, []);

  useEffect(() => {
    for (const id of new Set(config.sources.map(source => source.document_id).filter(Boolean))) {
      if (sections[id] || inflightSectionsRef.current.has(id)) continue;
      inflightSectionsRef.current.add(id);
      void sftApi.sections(id)
        .then(result => setSections(prev => ({ ...prev, [id]: result.sections })))
        .catch(error => { setMessage(errorMessage(error)); setSections(prev => ({ ...prev, [id]: [] })); })
        .finally(() => { inflightSectionsRef.current.delete(id); });
    }
  }, [config.sources, sections]);

  const inspect = async (id: string) => {
    selectedRunRef.current = id;
    const [item, result] = await Promise.all([sftApi.get(id), sftApi.examples(id)]);
    if (selectedRunRef.current !== id) return;
    setRun(item);
    setExamples(result.examples);
    setErrors(result.unit_errors);
    setRuns(prev => [item, ...prev.filter(other => other.id !== id)]);
  };

  useEffect(() => {
    if (!run?.id || !active) return;
    const id = run.id;
    let cancelled = false;
    let timer: number | undefined;
    const tick = async () => {
      try {
        await inspect(id);
      } catch (error) {
        if (!cancelled) setMessage(errorMessage(error));
      } finally {
        if (!cancelled && selectedRunRef.current === id) {
          timer = window.setTimeout(() => void tick(), 2500);
        }
      }
    };
    timer = window.setTimeout(() => void tick(), 2500);
    return () => {
      cancelled = true;
      if (timer !== undefined) window.clearTimeout(timer);
    };
  }, [run?.id, active]);

  const act = async (op: () => Promise<void>) => {
    setBusy(true);
    setMessage('');
    try { await op(); } catch (error) { setMessage(errorMessage(error)); } finally { setBusy(false); }
  };
  const alter = (index: number, patch: Partial<SourceSelection>) => change({ sources: config.sources.map((s, i) => i === index ? { ...s, ...patch } : s) });
  const filtered = examples.filter(e => e.split === split);
  const current = filtered.find(e => e.example_id === selected) ?? filtered[0];
  const validForm = config.sources.every(s => s.document_id && (!s.first_page || !s.last_page || s.first_page <= s.last_page)) &&
    config.objective.trim().length >= 5 && config.task_types.length > 0 && Boolean(config.model);

  return <section className="mx-auto max-w-7xl space-y-4 px-5 py-6">
    <h1 className="flex items-center gap-2 text-xl font-semibold"><BookOpen className="size-5 text-cyan-400" />Данные для дообучения</h1>
    {message && <p role="alert" className="rounded-lg border border-rose-600/50 bg-rose-950/60 p-3 text-sm">{message}</p>}
    <div className="grid gap-4 xl:grid-cols-[1.15fr_1fr]">
      <form className={`${box} space-y-3`} onSubmit={e => { e.preventDefault(); void act(async () => inspect((await sftApi.start(config)).id)); }}>
        <h2 className="font-semibold">Новый набор</h2>
        {config.sources.map((source, index) => <fieldset key={index} className="space-y-2 rounded-lg border border-slate-800 p-3">
          <legend className="px-1 text-xs text-slate-400">Книга или раздел {index+1}</legend>
          <div className="flex gap-2"><select aria-label={`Книга ${index+1}`} className={field} value={source.document_id} onChange={e => alter(index, blankSource(e.target.value))}>
            <option value="">Выберите импортированный PDF</option>
            {documents.map(d => <option key={d.job_id} value={d.job_id}>{d.title}</option>)}
          </select>{config.sources.length > 1 && <button type="button" aria-label="Убрать источник" className={button} onClick={() => change({sources: config.sources.filter((_, i) => i !== index)})}><Trash2 className="size-4" /></button>}</div>
          <select aria-label={`Раздел ${index+1}`} className={field} value={source.section_ids[0] ?? ''} onChange={e => alter(index, {section_ids: e.target.value ? [e.target.value] : []})}>
            <option value="">Все разделы выбранных страниц</option>
            {(sections[source.document_id] ?? []).map(s => <option key={s.id} value={s.id}>{s.path.join(' › ') || 'Корневой раздел'} ({s.pages[0] ?? '—'}–{s.pages.at(-1) ?? '—'})</option>)}
          </select>
          <div className="grid grid-cols-2 gap-2 text-xs">
            <label>Страница PDF от<input className={field} type="number" min="1" value={source.first_page ?? ''} onChange={e => alter(index, {first_page: e.target.valueAsNumber || null})} /></label>
            <label>До включительно<input className={field} type="number" min="1" value={source.last_page ?? ''} onChange={e => alter(index, {last_page: e.target.valueAsNumber || null})} /></label>
          </div>
        </fieldset>)}
        <button type="button" className={button} disabled={config.sources.length >= 12} onClick={() => change({sources: [...config.sources, blankSource()]})}><Plus className="size-4" />Добавить источник</button>
        <label className="block text-xs">Учебная цель<textarea className={field} rows={2} maxLength={500} value={config.objective} onChange={e => change({objective: e.target.value})} /></label>
        <fieldset className="flex flex-wrap gap-3 text-xs"><legend className="mb-1">Типы заданий</legend>
          {(Object.keys(labels) as TaskType[]).map(type => <label key={type} className="flex gap-1"><input type="checkbox" checked={config.task_types.includes(type)} onChange={e => change({task_types: e.target.checked ? [...config.task_types, type] : config.task_types.filter(t => t !== type)})} />{labels[type]}</label>)}
        </fieldset>
        <div className="grid grid-cols-2 gap-2 text-xs">
          <label>Локальная модель<select className={field} value={config.model} onChange={e => change({model: e.target.value})}><option value="">Выберите Ollama</option>{models.map(model => <option key={model}>{model}</option>)}</select></label>
          <label>Язык заданий<select className={field} value={config.language} onChange={e => change({language: e.target.value as DatasetConfig['language']})}><option value="ru">Русский</option><option value="en">English</option></select></label>
        </div>
        <label className="block text-xs">Профиль проверки<select className={field} value={config.profile ?? ''} onChange={e => change({profile: e.target.value === 'negation-evidence-v1' ? e.target.value : null})}>
          <option value="">Кандидаты для рецензии</option><option value="negation-evidence-v1">Отрицание и отсутствие сведений</option>
        </select></label>
        <details className="text-xs"><summary className="cursor-pointer py-1 text-slate-300">Параметры запуска и размеры выборок</summary>
          <div className="grid grid-cols-3 gap-2 mt-2">
            {splits.map(key => <label key={key}>{key}<input className={field} type="number" min="0" max="90" value={config.split_sizes[key]} onChange={e => change({split_sizes: {...config.split_sizes, [key]: e.target.valueAsNumber || 0}})} /></label>)}
            {([['seed','Seed',0,2147483647],['material_limit','Учебных единиц',1,32],['candidates_per_unit','Кандидатов на единицу',1,4],['max_tokens','Токены ответа',256,4096],['temperature','Температура',0,1]] as const).map(([key,title,min,max]) =>
              <label key={key}>{title}<input className={field} type="number" min={min} max={max} step={key === 'temperature' ? .1 : 1} value={config[key]} onChange={e => change({[key]: e.target.valueAsNumber || min})} /></label>)}
          </div>
        </details>
        <button type="submit" className={primary} disabled={!validForm || busy}><Play className="size-4" />Запустить подготовку</button>
      </form>
      <div className="space-y-4">
        <div className={`${box} space-y-3`}>
          <h2 className="font-semibold">Прогоны</h2>
          <select aria-label="Прогон" className={field} value={run?.id ?? ''} onChange={e => { if (e.target.value) void act(() => inspect(e.target.value)); }}>
            <option value="">Выберите прогон</option>{runs.map(item => <option key={item.id} value={item.id}>{item.config.objective} · {item.id.slice(-8)}</option>)}
          </select>
          {run && <>
            <p role="status" className="text-sm">{statuses[run.status] ?? run.status} · {run.stage} · {run.done}/{run.total} единиц</p>
            {run.task_id && <p className="break-all font-mono text-xs text-slate-400">Задача {run.task_id}</p>}
            {run.config.profile && <p className="text-xs text-slate-400">Семантический контракт fact-claim/1</p>}
            <progress className="w-full accent-indigo-500" value={run.done} max={run.total || 1} />
            <div className="grid grid-cols-3 gap-2 text-xs">{splits.map(s => <div key={s} className="rounded-lg bg-slate-950 p-2">{s} <strong className="float-right">{run.accepted_by_split[s] ?? 0}</strong></div>)}</div>
            <p className="text-xs text-slate-400">Кандидаты {run.counts.candidate ?? 0} · На проверке {run.counts.needs_review ?? 0} · Отклонены {run.counts.rejected ?? 0} · Дубликаты {run.duplicate_count}</p>
            {[run.error, ...run.warnings, ...Object.values(errors)].filter(Boolean).map((warning, i) => <p key={i} className="text-xs text-amber-300">{warning}</p>)}
            <div className="flex flex-wrap gap-2">
              {active ? <button className={button} disabled={busy || run.status === 'pausing'} onClick={() => void act(async () => { await sftApi.control(run.id, 'cancel'); await inspect(run.id); })}><Square className="size-4" />Остановить</button> :
                run.status !== 'completed' && <button className={button} disabled={busy} onClick={() => void act(async () => { await sftApi.control(run.id, 'resume'); await inspect(run.id); })}><Play className="size-4" />Продолжить</button>}
              <button className={button} disabled={busy || active || !run.counts.accepted} onClick={() => void act(async () => { await sftApi.publish(run.id); await inspect(run.id); })}><Download className="size-4" />Сформировать пакет</button>
            </div>
            {run.config.profile && <button className={button} disabled={busy || active || !run.accepted_by_split.train}
              onClick={() => void act(async () => { await sftApi.publishSemantic(run.id); await inspect(run.id); })}>
              <Download className="size-4" />Опубликовать семантический train
            </button>}
            {run.semantic_exports?.map(version => <div key={version.dataset_version} className="flex flex-wrap items-center gap-2 text-xs">
              <span className="text-slate-400">{version.dataset_version}</span>
              <a className={button} href={sftApi.semanticDownload(run.id, version.dataset_version)}>Семантический Train ZIP</a>
            </div>)}
            {run.exports.map(version => <div key={version.id} className="flex flex-wrap items-center gap-2 text-xs">
              <span className="text-slate-400">{version.id.slice(0, 12)}</span>
              <a className={button} href={sftApi.download(run.id, version.id, 'train-only')}>Train ZIP</a>
              <a className={button} href={sftApi.download(run.id, version.id, 'evaluator')}>Пакет оценщика</a>
            </div>)}
          </>}
        </div>
        {run && <div className={`${box} space-y-3`}>
          <h2 className="font-semibold">Учебные примеры</h2>
          <div className="flex gap-2">{splits.map(s => <button key={s} className={s === split ? primary : button} onClick={() => { setSplit(s); setSelected(undefined); }}>{s}</button>)}</div>
          {filtered.length > 0 && <select aria-label="Учебный пример" className={field} value={current?.example_id ?? ''} onChange={e => setSelected(e.target.value)}>
            {filtered.map((item, i) => <option key={item.example_id} value={item.example_id}>{i+1} · {labels[item.task_type]} · {statuses[item.review_status]}</option>)}
          </select>}
          {split === 'test' && current ? <p className="text-xs text-slate-400">{current.example_id.slice(0, 16)} · {current.group_id}. Условия и ответы входят в пакет оценщика.</p> : current && <>
            <article className="space-y-2 text-sm">
              <p className="whitespace-pre-wrap">{current.input}</p>
              <p className="whitespace-pre-wrap text-cyan-200">{current.target}</p>
              {current.unit && <p className="text-xs text-slate-400">{current.unit.concept} · {current.unit.applicability}</p>}
              {current.source_refs?.map(ref => <blockquote key={ref.krm_id} className="border-l border-slate-700 pl-2 text-xs text-slate-400">
                {ref.title} · {ref.section.at(-1)} · PDF {ref.pdf_page ?? '—'}{ref.printed_page ? ` (печатная ${ref.printed_page})` : ''}<br />{ref.anchor}
              </blockquote>)}
              {current.validation_results?.map(check => <p key={check.name} className={`text-xs ${check.status === 'failed' ? 'text-rose-300' : 'text-slate-400'}`}>{check.status === 'passed' ? '✓' : check.status === 'failed' ? '✗' : '◌'} {check.detail}</p>)}
              {Object.entries(current.terms ?? {}).map(([term, localized]) => <p key={term} className="text-xs text-slate-400">{term} → {localized}</p>)}
              {current.review && <p className="text-xs text-slate-400">{current.review.kind === 'program' ? 'Программная проверка' : `Рецензент ${current.review.reviewer}`} · {current.review.basis}</p>}
            </article>
            {!active && current.generation_metadata?.method === 'local_llm' && <ReviewPanel key={`${current.example_id}-${current.review_status}`} example={current} save={review => act(async () => { await sftApi.review(run.id, current.example_id, review); await inspect(run.id); })} />}
          </>}
        </div>}
      </div>
    </div>
  </section>;
}
