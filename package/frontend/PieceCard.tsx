import { useId, useLayoutEffect } from 'react'
import { Handle, Position, useStore, useUpdateNodeInternals, type Node, type NodeProps } from '@xyflow/react'
import { BrainCircuit, ChartBar, Columns2, Database, GitFork, ScanLine, ScanText, Table2, SlidersHorizontal, Plus, Layers3, CornerDownRight } from 'lucide-react'
import { cardHeight, cardWidth } from './starter'
import { mirrorKind } from './objectRefs'
import { canUpload } from './runtime'
import type { Card } from './canvasView'
import { inletId, outletId, type Route } from './canvasPorts'

export function PieceIcon({ type }: { type: string }) {
  const [Icon, color] = type === 'group' ? [Layers3, 'accent'] as const
    : type === 'object.Model@1' ? [BrainCircuit, 'blue'] as const
    : type === 'object.Data@1' ? [Database, 'blue'] as const
    : type === 'boundary' ? [CornerDownRight, 'blue'] as const
    : type.startsWith('dataset.') ? [Database, 'accent'] as const
    : type === 'model.Define@1' ? [SlidersHorizontal, 'red'] as const
    : type.includes('Split') ? [GitFork, 'blue'] as const
    : type.includes('Fit') ? [BrainCircuit, 'red'] as const
    : type === 'table.FeatureImportance@1' ? [ChartBar, 'accent'] as const
    : type === 'table.TextSimilarity@1' ? [Columns2, 'gold'] as const
    : type === 'table.ExtractFeatures@1' ? [ScanText, 'gold'] as const
    : type.includes('Prepare') ? [SlidersHorizontal, 'gold'] as const
    : /Predict|Infer/.test(type) ? [ScanLine, 'blue'] as const
    : [Table2, 'accent'] as const
  return <span className={'symbol ' + color}><Icon size={18} /></span>
}

export type CardNode = Node<{
  card: Card
  choices: (source: string, target: string) => Route[]
  addInput?: () => void
  preview?: React.ReactNode
}, 'piece'>

// 只让当前拖线经过的目标拼图显示提示。吸附后的线头位置不代表指针位置。
function useWireHint({ card, choices }: CardNode['data']) {
  return useStore(state => {
    const drag = state.connection
    if (!drag.inProgress || drag.fromHandle.nodeId === card.id || card.boundary) return
    const point = state.nodeLookup.get(card.id)?.internals.positionAbsolute
    if (!point) return
    const [x, y, zoom] = state.transform
    const dx = (drag.pointer.x - x) / zoom - point.x
    const dy = (drag.pointer.y - y) / zoom - point.y
    if (drag.toHandle?.nodeId !== card.id && (dx < 0 || dx > cardWidth || dy < 0 || dy > cardHeight)) return
    const from = drag.fromHandle
    const matches = from.type === 'source' ? choices(from.nodeId, card.id) : choices(card.id, from.nodeId)
    if (!matches.length) return '没有可用的连接'
    return matches.length === 1 ? '松开连接' : '松开选择输出'
  })
}

// 所有连线共用拼图两侧的中心点。没有输入或输出的一侧保留圆边。
const center = cardHeight / 2
function side(output: boolean, connected: boolean) {
  const dir = output ? 1 : -1
  const x = output ? cardWidth - 3 : 0
  const start = output ? 1 : cardHeight - 1
  const end = output ? cardHeight - 1 : 1
  const radius = 22
  const corner = x - dir * radius
  if (!connected) return {
    path: `H${corner} q${dir * radius} 0 ${dir * radius} ${dir * radius}
      V${end - dir * radius} Q${x} ${end} ${corner} ${end}`,
    arc: '',
  }
  const point = (dx: number, dy: number) => `${x + dx} ${center + dir * dy}`
  const arc = `${point(0, -7)} C${point(0, -4)} ${point(1, -3)} ${point(3, -4)}
    C${point(7, -6)} ${point(10, -4)} ${point(10, 0)}
    C${point(10, 4)} ${point(7, 6)} ${point(3, 4)}
    C${point(1, 3)} ${point(0, 4)} ${point(0, 7)}`
  const path = `H${corner} C${x - dir * 7} ${start} ${x} ${start + dir * 7} ${point(0, -7)}
    L${arc} C${x} ${end - dir * 7} ${x - dir * 7} ${end} ${corner} ${end}`
  return { path, arc: 'M' + arc }
}

export function PieceCard({ id, data, selected }: NodeProps<CardNode>) {
  const { card } = data
  const { name, type, summary: text } = card
  const hint = useWireHint(data)
  const hasInput = card.inputs.length > 0, hasOutput = card.outputs.length > 0
  const refresh = useUpdateNodeInternals()
  useLayoutEffect(() => { refresh(id) }, [id, hasInput, hasOutput, refresh])
  const summary = canUpload && type === 'dataset.File@1' ? text.replace(/^[0-9a-f]{12}-/, '') : text
  const inlet = side(false, hasInput)
  const outlet = side(true, hasOutput)
  const color = card.outputs.length === 1 && card.outputs[0].model ? '#e99d80' : 'var(--outlet)'
  const gradient = useId()
  const variant = mirrorKind(type) ? ' mirror' : type === 'group' ? ' grouped'
    : card.boundary ? ' boundary' : type === 'model.Define@1' ? ' model-definition' : ''
  return <article style={{ width: cardWidth }} className={'piece' + variant + (selected ? ' active' : '')}>
    <div className="piece-head" style={{ height: cardHeight }} title={`${name} · ${id}\n${summary}`}>
      <svg className="outline" width={cardWidth} height={cardHeight} aria-hidden="true">
        <linearGradient id={gradient} x2=".25" y2="1">
          <stop stopColor="var(--top)" /><stop offset="1" stopColor="var(--bottom)" />
        </linearGradient>
        <path d={`M${cardWidth / 2} 1 ${outlet.path} ${inlet.path} Z`} fill={`url(#${gradient})`} />
        {hasInput && <path data-inlet={inletId} d={inlet.arc} stroke="var(--inlet)" />}
        {hasOutput && <g data-outlet={outletId} stroke={color}>
          <path d={outlet.arc} /><circle cx={cardWidth + 3} cy={center} r={1.7} fill={color} stroke="none" />
        </g>}
      </svg>
      <PieceIcon type={type} />
      <strong>{name}</strong>
      {card.mirror && <small className="mirror-version">{card.mirror}</small>}
      {card.version && <small className="call-version">第 {card.version} 版</small>}
      {hint && <small className="wire-hint">{hint}</small>}
    </div>
    {data.preview}
    {hasInput && <Handle id={inletId} type="target" position={Position.Left}
      isConnectable={!card.boundary} style={{ top: center }}
      title={card.inputs.length === 1 ? card.inputs[0].label : '连接上游拼图'} />}
    {hasOutput && <Handle id={outletId} type="source" position={Position.Right}
      isConnectable={!card.boundary} style={{ top: center }}
      title={card.outputs.length === 1 ? card.outputs[0].label : '拖到下游拼图，自动匹配输出'} />}
    {data.addInput && <button className="more nodrag" onClick={data.addInput}><Plus size={14} />添加输入</button>}
  </article>
}
