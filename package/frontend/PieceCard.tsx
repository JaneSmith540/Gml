import { useEffect } from 'react'
import { Handle, Position, useUpdateNodeInternals, type Node, type NodeProps } from '@xyflow/react'
import { BarChart3, BrainCircuit, Database, GitFork, ScanLine, Table2, SlidersHorizontal, Plus } from 'lucide-react'
import { slots, title, caption, cardWidth } from './starter'
import { canUpload } from './runtime'
import type { Block, Piece } from './workflow'

export function PieceIcon({ type }: { type: string }) {
  const [Icon, color] = type.startsWith('dataset.') ? [Database, 'accent'] as const
    : type.includes('Split') ? [GitFork, 'blue'] as const
    : type.includes('Fit') ? [BrainCircuit, 'red'] as const
    : type.includes('Prepare') ? [SlidersHorizontal, 'gold'] as const
    : type.includes('Profile') ? [BarChart3, 'gold'] as const
    : /Predict|Infer/.test(type) ? [ScanLine, 'blue'] as const
    : [Table2, 'accent'] as const
  return <span className={'symbol ' + color}><Icon size={18} /></span>
}

export type CardNode = Node<{
  block: Block
  piece: Piece
  reverse: boolean
  addInput: () => void
}, 'piece'>

// 画布只展示短名称，悬停和详情面板保留完整的端口说明。
const portNames = new Map([
  ['table.Prepare@1.data', '学习数据'],
  ['table.Prepare@1.other', '待处理数据'],
  ['table.Prepare@1.prepared', '特征表'],
  ['table.Prepare@1.rules', '处理规则'],
  ['table.Evaluate@1.data', '预测表'],
])

export function PieceCard({ id, data, selected }: NodeProps<CardNode>) {
  const { block, piece, reverse } = data
  const inputs = slots(block, piece)
  const outputs = Object.entries(piece.outputLabels)
  const refresh = useUpdateNodeInternals()
  useEffect(() => { refresh(id) }, [id, reverse, inputs.length, block.type, refresh])
  const spread = Object.keys(piece.multipleInputs).length > 0
  const text = caption(block, piece)
  const summary = canUpload && block.type === 'dataset.File@1' ? text.replace(/^[0-9a-f]{12}-/, '') : text
  return <article style={{ width: cardWidth }} className={'piece' + (selected ? ' active' : '')}>
    <div className="piece-head">
      <PieceIcon type={block.type} />
      <strong title={title(block, piece)}>{title(block, piece)}</strong>
      <code title={id}>{id}</code>
      <div className="caption" title={summary}>{summary}</div>
    </div>
    <div className={'sockets' + (reverse ? ' reverse' : '')}>
      <div className="inputs">
        {inputs.map(({ slot, label }) =>
          <div key={slot} title={label}><span>{portNames.get(block.type + '.' + slot) ?? label}</span>
            <Handle id={slot} type="target" position={reverse ? Position.Right : Position.Left} />
          </div>)}
      </div>
      <div className="outputs">
        {outputs.map(([key, label]) =>
          <div key={key} title={label} className={piece.contract.outputs[key].kind === 'Model' ? 'model' : ''}>
            <span>{portNames.get(block.type + '.' + key) ?? label}</span>
            <Handle id={key} type="source" position={reverse ? Position.Left : Position.Right} />
          </div>)}
      </div>
    </div>
    {spread && <button className="more nodrag" onClick={data.addInput}><Plus size={14} />添加输入</button>}
  </article>
}
