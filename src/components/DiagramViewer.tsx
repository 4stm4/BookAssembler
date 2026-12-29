import React, { useMemo, useState } from 'react';
import { Cpu, Copy, Check, RefreshCw, Image as ImageIcon, ListTree, Code2, AlertTriangle } from 'lucide-react';
import kaeApi, { type DiagramPinout } from '../api/client';

export interface DiagramNodeItem {
  id: string;
  label: string;
  kind: string;
  gate?: string | null;
  members?: string[];
}

export interface DiagramEdgeItem {
  from: string;
  to: string;
  label?: string;
}

export interface DiagramSignalItem {
  name: string;
  direction: string;
  description: string;
}

export interface DiagramModel {
  title: string;
  diagram_type: string;
  summary: string;
  nodes: DiagramNodeItem[];
  edges: DiagramEdgeItem[];
  signals: DiagramSignalItem[];
  pinout?: DiagramPinout;
}

interface DiagramViewerProps {
  jobId: string;
  blockId: string;
  altText: string;
  labelCount?: number;
  initialModel?: DiagramModel | null;
  initialMermaid?: string;
  initialSummary?: string;
  initialVerified?: boolean;
}

const NODE_COLORS: Record<string, { fill: string; stroke: string; badge: string; text: string }> = {
  input:    { fill: '#064e3b', stroke: '#34d399', badge: '#10b981', text: '#ecfdf5' },
  output:   { fill: '#78350f', stroke: '#fbbf24', badge: '#f59e0b', text: '#fffbeb' },
  gate:     { fill: '#4c1d95', stroke: '#a78bfa', badge: '#8b5cf6', text: '#f5f3ff' },
  register: { fill: '#164e63', stroke: '#22d3ee', badge: '#06b6d4', text: '#ecfeff' },
  bus:      { fill: '#334155', stroke: '#94a3b8', badge: '#64748b', text: '#f8fafc' },
  block:    { fill: '#1e293b', stroke: '#60a5fa', badge: '#3b82f6', text: '#eff6ff' },
};

const DIR_BADGE: Record<string, string> = {
  in: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30',
  out: 'bg-amber-500/15 text-amber-300 border-amber-500/30',
  inout: 'bg-cyan-500/15 text-cyan-300 border-cyan-500/30',
  internal: 'bg-slate-700/60 text-slate-300 border-slate-600/40',
};

function PinoutPreview({ pinout, id }: { pinout: DiagramPinout; id: string }) {
  const [x0, y0, x1, y1] = pinout.body;
  const fontSize = pinout.width * .014;
  const inset = fontSize / 4;
  const leftXs = pinout.pins.filter((pin) => pin.side === 'left').map((pin) => pin.x);
  const rightXs = pinout.pins.filter((pin) => pin.side === 'right').map((pin) => pin.x);
  const leftEnd = leftXs.length ? Math.min(...leftXs) : x0;
  const rightEnd = rightXs.length ? Math.max(...rightXs) : x1;
  const marker = `url(#pinout-arrow-${id})`;
  return (
    <svg viewBox={`0 0 ${pinout.width} ${pinout.height}`} className="w-full h-auto max-h-[560px]"
      role="img" aria-label={pinout.chip} fill="#e2e8f0" fontSize={fontSize}>
      <defs>
        <marker id={`pinout-arrow-${id}`} viewBox="0 0 10 10" refX="8" refY="5"
          markerWidth="5" markerHeight="5" orient="auto-start-reverse">
          <path d="M 0 1 L 9 5 L 0 9 z" fill="#94a3b8" />
        </marker>
      </defs>
      <rect x={x0} y={y0} width={x1-x0} height={y1-y0} fill="#1e293b" stroke="#94a3b8" />
      <text x={(x0+x1)/2} y={(y0+y1)/2} textAnchor="middle" fontSize={fontSize*1.6}>{pinout.chip}</text>
      {pinout.pins.map((pin) => {
        const left = pin.side === 'left';
        const inner = left ? x0 : x1;
        return (
          <g key={`${pin.side}-${pin.y}`} dominantBaseline="middle">
            <line x1={pin.x} y1={pin.y} x2={inner} y2={pin.y} stroke="#94a3b8"
              markerStart={pin.direction === 'out' || pin.direction === 'inout' ? marker : undefined}
              markerEnd={pin.direction === 'in' || pin.direction === 'inout' ? marker : undefined} />
            <text x={pin.x + (left ? -inset : inset)} y={pin.y} textAnchor={left ? 'end' : 'start'}
              textDecoration={pin.active_low ? 'overline' : undefined}>{pin.name}</text>
            <text x={inner + (left ? inset : -inset)} y={pin.y} textAnchor={left ? 'start' : 'end'}>{pin.number}</text>
          </g>
        );
      })}
      {pinout.groups.map((group) => {
        const left = group.side === 'left';
        const x = group.x ?? (left ? leftEnd-pinout.width*.20 : rightEnd+pinout.width*.10);
        const middle = (group.y0+group.y1)/2;
        const labelX = x + (left ? -inset : inset);
        const lines = wrapLines(group.label, 12);
        return (
          <g key={`${group.side}-${group.y0}-${group.y1}`}>
            <path d={`M ${x} ${group.y0} V ${group.y1}`} stroke="#94a3b8" />
            <text x={labelX} y={middle - (lines.length-1)*fontSize/2} textAnchor={left ? 'end' : 'start'}
              dominantBaseline="middle">
              {lines.map((line, index) => <tspan key={index} x={labelX} dy={index ? fontSize : 0}>{line}</tspan>)}
            </text>
          </g>
        );
      })}
    </svg>
  );
}

function computeLayout(rawNodes: DiagramNodeItem[], edges: DiagramEdgeItem[]) {
  const seenIds = new Set<string>();
  const nodes: DiagramNodeItem[] = [];
  for (const n of rawNodes) {
    if (!n || !n.id || seenIds.has(n.id)) continue;
    seenIds.add(n.id);
    nodes.push(n);
  }
  if (!nodes.length) {
    return { pos: {}, routes: [], top: 0, width: 360, height: 160 };
  }
  const outAdj: Record<string, string[]> = {};
  const inDeg: Record<string, number> = {};
  const kindById: Record<string, string> = {};
  for (const n of nodes) {
    outAdj[n.id] = [];
    inDeg[n.id] = 0;
    kindById[n.id] = n.kind || 'block';
  }
  for (const e of edges) {
    if (outAdj[e.from] && inDeg[e.to] !== undefined && kindById[e.from] !== 'output' && kindById[e.to] !== 'input') {
      outAdj[e.from].push(e.to);
      inDeg[e.to] += 1;
    }
  }
  const layer: Record<string, number> = {};
  for (const n of nodes) layer[n.id] = 0;
  const queue = nodes
    .filter((n) => inDeg[n.id] === 0 || n.kind === 'input')
    .map((n) => n.id);
  const visited = new Set<string>();
  while (visited.size < nodes.length) {
    if (!queue.length) {
      const remaining = nodes.filter((n) => !visited.has(n.id));
      if (!remaining.length) break;
      const seed = remaining.reduce(
        (best, item) => inDeg[item.id] < inDeg[best.id] ? item : best,
      );
      queue.push(seed.id);
    }
    const u = queue.shift()!;
    if (visited.has(u)) continue;
    visited.add(u);
    for (const v of outAdj[u] || []) {
      if (!visited.has(v) && layer[v] <= layer[u] && layer[u] < 5) {
        layer[v] = layer[u] + 1;
      }
      inDeg[v] -= 1;
      if (inDeg[v] === 0 && !visited.has(v)) queue.push(v);
    }
  }
  const maxLayer = Math.max(0, ...Object.values(layer));
  const hasNonOut = nodes.some((n) => n.kind !== 'output');
  if (hasNonOut) {
    for (const n of nodes) {
      if (n.kind === 'output') {
        layer[n.id] = Math.max(1, maxLayer);
      } else if (n.kind === 'input') {
        layer[n.id] = 0;
      }
    }
  }
  const cols: Record<number, DiagramNodeItem[]> = {};
  for (const n of nodes) {
    const c = layer[n.id] ?? 0;
    (cols[c] = cols[c] || []).push(n);
  }
  const colKeys = Object.keys(cols).map(Number).sort((a, b) => a - b);
  const nodeW = 168;
  const colGap = 76;
  const rowGap = 24;
  const padX = 24;
  const padY = 24;
  const heights = Object.fromEntries(nodes.map((n) => [n.id, Math.max(54, nodeLines(n).length * 12 + 20)]));
  const columnHeight = (items: DiagramNodeItem[]) =>
    items.reduce((height, n) => height + heights[n.id], 0) + Math.max(0, items.length - 1) * rowGap;
  const totalH = padY * 2 + Math.max(54, ...colKeys.map((k) => columnHeight(cols[k])));
  const totalW = padX * 2 + colKeys.length * nodeW + Math.max(0, colKeys.length - 1) * colGap;

  const pos: Record<string, { x: number; y: number; w: number; h: number; col: number }> = {};
  colKeys.forEach((k, ci) => {
    const items = cols[k];
    let y = (totalH - columnHeight(items)) / 2;
    items.forEach((n) => {
      pos[n.id] = {
        x: padX + ci * (nodeW + colGap),
        y,
        w: nodeW,
        h: heights[n.id],
        col: ci,
      };
      y += heights[n.id] + rowGap;
    });
  });
  let topLanes = 0;
  let bottomLanes = 0;
  const routes = edges.map((e) => {
    const a = pos[e.from];
    const b = pos[e.to];
    if (!a || !b) return null;
    const y1 = a.y + a.h / 2;
    const y2 = b.y + b.h / 2;
    if (a.col === b.col) {
      const x = a.x + a.w / 2;
      const fromY = a.y < b.y ? a.y + a.h : a.y;
      const toY = a.y < b.y ? b.y : b.y + b.h;
      return { path: `M ${x} ${fromY} L ${x} ${toY}`, labelX: x + 6, labelY: (fromY + toY) / 2 };
    }
    if (b.col === a.col + 1) {
      const x1 = a.x + a.w;
      const x2 = b.x;
      const midX = (x1 + x2) / 2;
      return {
        path: `M ${x1} ${y1} C ${midX} ${y1}, ${midX} ${y2}, ${x2} ${y2}`,
        labelX: midX, labelY: (y1 + y2) / 2 - 5,
      };
    }
    const above = b.col > a.col && (y1 + y2) < totalH;
    if (above) topLanes += 1;
    else bottomLanes += 1;
    const laneY = above ? padY - 16 * topLanes : totalH - padY + 16 * bottomLanes;
    const x1 = a.x + a.w - 9;
    const x2 = b.x + 9;
    const fromY = above ? a.y : a.y + a.h;
    const toY = above ? b.y : b.y + b.h;
    return {
      path: `M ${x1} ${fromY} V ${laneY} H ${x2} V ${toY}`,
      labelX: (x1 + x2) / 2, labelY: laneY - 5,
    };
  });
  const top = -16 * topLanes;
  return { pos, routes, top, width: Math.max(360, totalW), height: Math.max(160, totalH + 16 * bottomLanes - top) };
}

function wrapLines(text: string, maxChars = 22): string[] {
  const words = text.split(/\s+/).filter(Boolean);
  const lines: string[] = [];
  let cur = '';
  for (const w of words) {
    if (!cur) {
      cur = w;
    } else if (cur.length + 1 + w.length <= maxChars) {
      cur = `${cur} ${w}`;
    } else {
      lines.push(cur);
      cur = w;
    }
    if (lines.length >= 2) break;
  }
  if (cur && lines.length < 3) lines.push(cur);
  return lines.slice(0, 3);
}

function nodeLines(node: DiagramNodeItem): string[] {
  return [node.label, ...(node.members || [])].flatMap((label) => wrapLines(label, 21));
}

export const DiagramViewer: React.FC<DiagramViewerProps> = ({
  jobId,
  blockId,
  altText,
  labelCount = 0,
  initialModel = null,
  initialMermaid = '',
  initialSummary = '',
  initialVerified = false,
}) => {
  const [model, setModel] = useState<DiagramModel | null>(initialModel);
  const [mermaid, setMermaid] = useState<string>(initialMermaid);
  const [summary, setSummary] = useState<string>(initialSummary || initialModel?.summary || '');
  const [verified, setVerified] = useState<boolean>(initialVerified);
  const [tab, setTab] = useState<'svg' | 'signals' | 'mermaid' | 'scan'>(
    initialModel && initialModel.nodes?.length > 0 ? 'svg' : 'scan',
  );
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);

  const layout = useMemo(() => {
    if (!model || !model.nodes?.length) return null;
    return computeLayout(model.nodes, model.edges || []);
  }, [model]);

  const handleReconstruct = async (force = false) => {
    setLoading(true);
    setError(null);
    try {
      const res = await kaeApi.reconstructDiagram(jobId, blockId, 'Russian', force);
      setModel(res.model);
      setMermaid(res.mermaid || '');
      setSummary(res.summary || res.model?.summary || '');
      setVerified(Boolean(res.verified));
      setTab(res.model?.nodes?.length ? 'svg' : 'signals');
    } catch (e: any) {
      setError(e?.message || 'Ошибка распознавания схемы');
    } finally {
      setLoading(false);
    }
  };

  const handleCopyMermaid = () => {
    if (!mermaid) return;
    navigator.clipboard?.writeText(mermaid).then(() => {
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    }).catch(() => {});
  };

  return (
    <div className="mt-2 pl-6 space-y-2" onClick={(e) => e.stopPropagation()}>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-1 bg-slate-900/80 p-0.5 rounded-lg border border-slate-700/60">
          {model && (
            <>
              <button
                onClick={() => setTab('svg')}
                className={`px-2 py-1 rounded text-[10px] font-mono flex items-center gap-1 transition-colors ${
                  tab === 'svg' ? 'bg-violet-600/30 text-violet-200' : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                <Cpu className="w-3 h-3" />
                Схема
              </button>
              <button
                onClick={() => setTab('signals')}
                className={`px-2 py-1 rounded text-[10px] font-mono flex items-center gap-1 transition-colors ${
                  tab === 'signals' ? 'bg-violet-600/30 text-violet-200' : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                <ListTree className="w-3 h-3" />
                Сигналы ({model.signals?.length || 0})
              </button>
              <button
                onClick={() => setTab('mermaid')}
                className={`px-2 py-1 rounded text-[10px] font-mono flex items-center gap-1 transition-colors ${
                  tab === 'mermaid' ? 'bg-violet-600/30 text-violet-200' : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                <Code2 className="w-3 h-3" />
                Mermaid
              </button>
            </>
          )}
          <button
            onClick={() => setTab('scan')}
            className={`px-2 py-1 rounded text-[10px] font-mono flex items-center gap-1 transition-colors ${
              tab === 'scan' ? 'bg-slate-700 text-white' : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            <ImageIcon className="w-3 h-3" />
            Оригинал
          </button>
        </div>

        <button
          disabled={loading}
          onClick={() => handleReconstruct(Boolean(model))}
          className="px-2.5 py-1 rounded text-[10px] font-mono bg-emerald-500/15 text-emerald-300 border border-emerald-500/30 hover:bg-emerald-500/25 disabled:opacity-50 flex items-center gap-1.5"
          title="Извлечь логическую схему, сигналы и векторный TikZ через vision-агент"
        >
          <RefreshCw className={`w-3 h-3 ${loading ? 'animate-spin' : ''}`} />
          {loading ? 'Распознаём…' : model ? 'Пересобрать схему' : 'Распознать схему'}
        </button>
      </div>

      {error && (
        <div className="text-[11px] text-red-400 bg-red-950/30 border border-red-500/30 rounded-lg px-2.5 py-1.5">
          {error}
        </div>
      )}

      {tab === 'svg' && model && layout && (
        <div className="rounded-xl border border-slate-700/80 bg-slate-950/90 p-3 space-y-2.5">
          <div className="flex items-center justify-between gap-2">
            <div className="text-xs font-semibold text-slate-100">{model.title}</div>
            {!verified && (
              <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded text-[9px] font-mono bg-amber-500/10 text-amber-300 border border-amber-500/25">
                <AlertTriangle className="w-2.5 h-2.5" />
                Сверить с оригиналом
              </span>
            )}
          </div>
          <div className="overflow-x-auto rounded-lg bg-slate-900/70 border border-slate-800 p-2">
            {model.pinout ? <PinoutPreview pinout={model.pinout} id={blockId} /> : (
            <svg
              viewBox={`0 ${layout.top} ${layout.width} ${layout.height}`}
              className="w-full h-auto max-h-[420px]"
              role="img"
              aria-label={model.title}
            >
              <defs>
                <marker
                  id={`arrow-${blockId}`}
                  viewBox="0 0 10 10"
                  refX="8"
                  refY="5"
                  markerWidth="6"
                  markerHeight="6"
                  orient="auto-start-reverse"
                >
                  <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#94a3b8" />
                </marker>
              </defs>

              {(model.edges || []).map((e, idx) => {
                const route = layout.routes[idx];
                if (!route) return null;
                return (
                  <g key={`${e.from}-${e.to}-${idx}`}>
                    <path
                      d={route.path}
                      fill="none"
                      stroke="#94a3b8"
                      strokeWidth="1.6"
                      markerEnd={`url(#arrow-${blockId})`}
                    />
                    {e.label && (
                      <text
                        x={route.labelX}
                        y={route.labelY}
                        textAnchor="middle"
                        fontSize="9"
                        fontFamily="monospace"
                        fill="#cbd5e1"
                        stroke="#0f172a"
                        strokeWidth="3"
                        paintOrder="stroke"
                      >
                        {e.label}
                      </text>
                    )}
                  </g>
                );
              })}

              {model.nodes.map((n) => {
                const p = layout.pos[n.id];
                if (!p) return null;
                const c = NODE_COLORS[n.kind] || NODE_COLORS.block;
                const textLines = nodeLines(n);
                const rx = n.kind === 'input' || n.kind === 'output' ? 16 : n.kind === 'gate' ? 6 : 8;
                return (
                  <g key={n.id}>
                    <rect
                      x={p.x}
                      y={p.y}
                      width={p.w}
                      height={p.h}
                      rx={rx}
                      fill={c.fill}
                      stroke={c.stroke}
                      strokeWidth={n.kind === 'register' ? 2.4 : 1.5}
                    />
                    {n.gate && (
                      <g>
                        <rect x={p.x + p.w - 42} y={p.y - 8} width={38} height={14} rx={4} fill={c.badge} />
                        <text
                          x={p.x + p.w - 23}
                          y={p.y + 2}
                          textAnchor="middle"
                          fontSize="8"
                          fontWeight="bold"
                          fontFamily="monospace"
                          fill="#ffffff"
                        >
                          {n.gate.slice(0, 6)}
                        </text>
                      </g>
                    )}
                    {textLines.map((ln, li) => (
                      <text
                        key={li}
                        x={p.x + p.w / 2}
                        y={p.y + p.h / 2 + (li - (textLines.length - 1) / 2) * 12 + 3}
                        textAnchor="middle"
                        fontSize="10.5"
                        fill={c.text}
                      >
                        {ln}
                      </text>
                    ))}
                  </g>
                );
              })}
            </svg>
            )}
          </div>
          {summary && (
            <p className="text-xs text-slate-300 leading-relaxed bg-slate-900/60 rounded-lg px-3 py-2 border border-slate-800">
              {summary}
            </p>
          )}
        </div>
      )}

      {tab === 'signals' && model && (
        <div className="rounded-xl border border-slate-700/80 bg-slate-950/90 p-3 space-y-2.5">
          {summary && <p className="text-xs text-slate-200 leading-relaxed">{summary}</p>}
          {model.signals?.length > 0 ? (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-[11px] border-collapse">
                <thead>
                  <tr className="border-b border-slate-800 text-slate-400 font-mono">
                    <th className="py-1 pr-3">Сигнал</th>
                    <th className="py-1 pr-3">Тип</th>
                    <th className="py-1">Назначение</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60">
                  {model.signals.map((s) => (
                    <tr key={s.name}>
                      <td className="py-1.5 pr-3 font-mono font-semibold text-slate-100">{s.name}</td>
                      <td className="py-1.5 pr-3">
                        <span className={`px-1.5 py-0.5 rounded text-[9px] font-mono border ${DIR_BADGE[s.direction] || DIR_BADGE.internal}`}>
                          {s.direction}
                        </span>
                      </td>
                      <td className="py-1.5 text-slate-300">{s.description}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <div className="text-xs text-slate-500">Список сигналов не выделен.</div>
          )}
        </div>
      )}

      {tab === 'mermaid' && mermaid && (
        <div className="rounded-xl border border-slate-700/80 bg-slate-950/90 p-3 space-y-2">
          <div className="flex justify-end">
            <button
              onClick={handleCopyMermaid}
              className="px-2 py-1 rounded text-[10px] font-mono bg-slate-800 text-slate-300 hover:text-white border border-slate-700 flex items-center gap-1"
            >
              {copied ? <Check className="w-3 h-3 text-emerald-400" /> : <Copy className="w-3 h-3" />}
              {copied ? 'Скопировано' : 'Копировать Mermaid'}
            </button>
          </div>
          <pre className="text-[11px] font-mono text-emerald-200 bg-slate-900 rounded-lg p-2.5 overflow-x-auto border border-slate-800">
            {mermaid}
          </pre>
        </div>
      )}

      {tab === 'scan' && (
        <div>
          <img
            src={`/api/v1/jobs/${jobId}/diagram/${blockId}`}
            alt={altText}
            className="max-w-md w-full rounded-lg border border-slate-700 bg-white"
            loading="lazy"
          />
          {labelCount > 0 && (
            <div className="mt-1 text-[10px] text-slate-500">{labelCount} надписей сохранено</div>
          )}
        </div>
      )}
    </div>
  );
};
