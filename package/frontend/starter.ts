import { modelSelection } from './modelFields.ts'
import type { Block, Piece, Workflow } from './workflow.ts'

export const cardWidth = 148
export const cardHeight = 50
export const portStep = 22
export const pieceHeight = (count: number) => cardHeight + Math.max(0, count - 2) * portStep
export const columnStep = cardWidth + 82
const rowStep = 118

export type Start = 'sklearn' | 'local' | 'empty'

export function starter(start: Start): Workflow {
  if (start === 'empty') return { schemaVersion: 1, nodes: {} }
  if (start === 'local') return {
    schemaVersion: 1,
    nodes: { source: { type: 'dataset.File@1' } },
    layout: { source: { x: 0, y: 0 } },
  }
  return {
    schemaVersion: 1,
    nodes: {
      source: { type: 'dataset.Sklearn@1', params: { dataset: 'load_iris' } },
      split: { type: 'table.Split@1', inputs: { data: 'source' }, params: { target: 'target' } },
      prep: { type: 'table.Prepare@1', inputs: { data: 'split.first', other: 'split.second' } },
      fit: { type: 'table.Fit@1', inputs: { data: 'prep.prepared' } },
      report: { type: 'table.Evaluate@1', inputs: { data: 'fit.predictions' } },
    },
    layout: {
      source: { x: 0, y: 0 }, split: { x: columnStep, y: 0 }, prep: { x: 2 * columnStep, y: 0 },
      fit: { x: 3 * columnStep, y: 0 }, report: { x: 4 * columnStep, y: 0 },
    },
  }
}

export function title(block: Block, piece: Piece) {
  if (block.name) return block.name
  if (block.type === 'table.SklearnOperation@1') {
    const field = piece.params.method
    const method = String(block.params?.method ?? field.default)
    return field.optionLabels?.[method]?.split('（')[0] || piece.label
  }
  if (block.type === 'model.Define@1') {
    const field = piece.params.algorithm
    const algorithm = String(block.params?.algorithm ?? field.default)
    return field.optionLabels?.[algorithm] ?? algorithm
  }
  const dataset = String(block.params?.dataset ?? piece.params.dataset?.default)
  const label = piece.params.dataset?.optionLabels?.[dataset]
  return label?.split(' · ')[0] || piece.label
}

export function caption(block: Block, piece: Piece) {
  const value = (key: string) => block.params?.[key] ?? piece.params[key]?.default
  const choice = (key: string) => piece.params[key]?.optionLabels?.[String(value(key))] ?? String(value(key))
  switch (block.type) {
    case 'dataset.Sklearn@1': return String(value('dataset')) + '()'
    case 'dataset.File@1': return String(value('file') || '请指定数据文件')
    case 'table.Split@1': return value('method') === 'holdout'
      ? '切片二占 ' + Number((Number(value('test_size')) * 100).toFixed(3)) + '%'
      : choice('method') + ' · 第 ' + value('fold') + ' / ' + value('folds') + ' 折'
    case 'table.SklearnOperation@1': return choice('method')
    case 'table.TextSimilarity@1': return value('left_column') && value('right_column')
      ? value('left_column') + ' ↔ ' + value('right_column') + ' · 匹配阈值 ' + value('threshold')
      : '请选择两列文本'
    case 'table.ExtractFeatures@1': return [value('image_column'), value('text_column')].filter(Boolean).join(' + ') || '请选择图片列或文本列'
    case 'table.Prepare@1': return '数字填补 · ' + choice('numeric')
    case 'model.Define@1': return piece.label + ' · ' + value('algorithm')
    case 'table.Fit@1': {
      const { field, algorithm, task, modalities } = modelSelection(block, piece)
      const model = block.inputs?.definition ? '模型来自 ' + block.inputs.definition : field?.optionLabels?.[algorithm] ?? algorithm
      const input = modalities.includes('tabular') || task === 'forecasting' ? '' :
        modalities.map(key => field?.searchCatalog?.modalities[key] ?? key).join(' + ')
      return model + ' · ' + input + (piece.params.task?.optionLabels?.[task] ?? task)
    }
    case 'table.Evaluate@1': return '预测任务 · ' + choice('task')
    case 'table.FeatureImportance@1': return choice('method')
    default: return piece.category
  }
}

export function position(graph: Workflow, id: string, index: number) {
  if (graph.layout && Object.hasOwn(graph.layout, id)) return graph.layout[id]
  return { x: (index % 3) * columnStep, y: Math.floor(index / 3) * rowStep }
}

type Socket = { key: string; label: string; slot: string; index?: number }

// 画布拖线时预留的空位不计入详情里的行数。限制空位数量，不限制已连接的表数。
export function inputRows(block: Block, piece: Piece, key: string) {
  const connected = block.inputs?.[key]?.length ?? 0
  const limit = connected + 256
  const count = Math.max(piece.multipleInputs[key], connected, Math.min(limit, block.inputCount ?? 0))
  return { connected, count, limit }
}

export function slots(block: Block, piece: Piece, allowAppend = false): Socket[] {
  return Object.entries(piece.inputLabels).flatMap<Socket>(([key, label]) => {
    const minimum = piece.multipleInputs[key]
    if (!minimum) return [{ key, label, slot: key }]
    const { connected, count } = inputRows(block, piece, key)
    const length = allowAppend && count === connected ? count + 1 : count
    return Array.from({ length }, (_, index) => ({
      key, label: '数据表 ' + (index + 1), slot: key + ':' + index, index,
    }))
  })
}
