import { useEffect, useId } from 'react'
import { Handle, Position, useUpdateNodeInternals, type Node, type NodeProps } from '@xyflow/react'
import { BrainCircuit, ChartBar, Columns2, Database, GitFork, ScanLine, ScanText, Table2, SlidersHorizontal, Plus, Layers3, CornerDownRight } from 'lucide-react'
import { cardWidth, pieceHeight, portStep } from './starter'
import { mirrorKind } from './objectRefs'
import { canUpload } from './runtime'
import type { Card } from './canvasView'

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
  reverse: boolean
  addInput?: () => void
  preview?: React.ReactNode
}, 'piece'>

// 从上到下排列端口。轮廓与拖线手柄共用这些中心点。
function centers(count: number, height: number) {
  return Array.from({ length: count }, (_, i) => (height + (2 * i + 1 - count) * portStep) / 2)
}

// 沿轮廓顺时针画右侧凸扣和左侧凹口。两侧使用相同的曲线，折返时整体镜像。
function side(ys: number[], height: number, output: boolean) {
  const dir = output ? 1 : -1
  const x = output ? cardWidth - 3 : 0
  const start = output ? 1 : height - 1
  const end = output ? height - 1 : 1
  const radius = ys.length > 1 ? 18 : 22
  const corner = x - dir * radius
  if (!ys.length) return {
    path: `H${corner} q${dir * radius} 0 ${dir * radius} ${dir * radius}
      V${end - dir * radius} Q${x} ${end} ${corner} ${end}`,
    arcs: [],
  }
  const arcs = ys.map(y => {
    const point = (dx: number, dy: number) => `${x + dx} ${y + dir * dy}`
    return `${point(0, -7)} C${point(0, -4)} ${point(1, -3)} ${point(3, -4)}
      C${point(7, -6)} ${point(10, -4)} ${point(10, 0)}
      C${point(10, 4)} ${point(7, 6)} ${point(3, 4)}
      C${point(1, 3)} ${point(0, 4)} ${point(0, 7)}`
  })
  const ordered = output ? arcs : [...arcs].reverse()
  const first = (output ? ys[0] : ys[ys.length - 1]) - dir * 7
  const last = (output ? ys[ys.length - 1] : ys[0]) + dir * 7
  const path = `H${corner} C${x - dir * 7} ${start} ${x} ${start + (first - start) * .4} ${x} ${first}
    ${ordered.map(arc => 'L' + arc).join(' ')}
    C${x} ${end + (last - end) * .4} ${x - dir * 7} ${end} ${corner} ${end}`
  return { path, arcs: arcs.map(arc => 'M' + arc) }
}

export function PieceCard({ id, data, selected }: NodeProps<CardNode>) {
  const { card, reverse } = data
  const { name, type, inputs, outputs, summary: text } = card
  const refresh = useUpdateNodeInternals()
  useEffect(() => { refresh(id) }, [id, reverse, inputs, outputs, refresh])
  const summary = canUpload && type === 'dataset.File@1' ? text.replace(/^[0-9a-f]{12}-/, '') : text
  const height = pieceHeight(Math.max(inputs.length, outputs.length))
  const left = centers(inputs.length, height)
  const right = centers(outputs.length, height)
  const inlet = side(left, height, false)
  const outlet = side(right, height, true)
  const gradient = useId()
  const variant = mirrorKind(type) ? ' mirror' : type === 'group' ? ' grouped'
    : card.boundary ? ' boundary' : type === 'model.Define@1' ? ' model-definition' : ''
  return <article style={{ width: cardWidth }} className={'piece' + variant + (selected ? ' active' : '')}>
    <div className="piece-head" style={{ height }} title={`${name} · ${id}\n${summary}`}>
      <svg className="outline" width={cardWidth} height={height} aria-hidden="true"
        style={{ transform: reverse ? 'scaleX(-1)' : undefined }}>
        <linearGradient id={gradient} x2=".25" y2="1">
          <stop stopColor="var(--top)" /><stop offset="1" stopColor="var(--bottom)" />
        </linearGradient>
        <path d={`M${cardWidth / 2} 1 ${outlet.path} ${inlet.path} Z`} fill={`url(#${gradient})`} />
        {inlet.arcs.map((d, i) => <path key={inputs[i].id} d={d} stroke="var(--inlet)" />)}
        {outlet.arcs.map((d, i) => {
          const key = outputs[i].id
          const color = outputs[i].model ? '#e99d80' : 'var(--outlet)'
          return <g key={key} stroke={color}><path d={d} /><circle cx={cardWidth + 3} cy={right[i]} r={1.7} fill={color} stroke="none" /></g>
        })}
      </svg>
      <PieceIcon type={type} />
      <strong>{name}</strong>
      {card.mirror && <small className="mirror-version">{card.mirror}</small>}
      {card.version && <small className="call-version">第 {card.version} 版</small>}
    </div>
    {data.preview}
    {inputs.map(({ id: slot, label }, i) =>
      <Handle key={slot} id={slot} type="target" position={reverse ? Position.Right : Position.Left}
        isConnectable={!card.boundary} style={{ top: left[i] }} title={label} />)}
    {outputs.map(({ id: key, label }, i) =>
      <Handle key={key} id={key} type="source" position={reverse ? Position.Left : Position.Right}
        isConnectable={!card.boundary} style={{ top: right[i] }} title={label} />)}
    {data.addInput && <button className="more nodrag" onClick={data.addInput}><Plus size={14} />添加输入</button>}
  </article>
}
