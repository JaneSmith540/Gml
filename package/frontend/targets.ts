import type { Workflow } from './workflow'

export type ColumnResult = {
  columns: string[]
  target?: string | string[]
  defaultTarget?: string
  quantileColumns?: string[]
  labels?: string[]
}

// 单列仍用原有字符串。多列按选中顺序保留完整列名，允许列名含逗号。
export function targetNames(value: unknown): string[] {
  if (Array.isArray(value)) return value.filter(name => typeof name === 'string')
  return typeof value === 'string' && value ? [value] : []
}

export function targetValue(names: string[]) {
  return names.length > 1 ? names : names[0] ?? ''
}

// 读取列名前只沿用明确配置的目标列，不为显示默认值执行上游。
export function targetContext(graph: Workflow, id: string) {
  let upstream: string | undefined
  let inherited: string | string[] | undefined
  let ref = graph.nodes[id].inputs?.data
  while (typeof ref === 'string') {
    const node = graph.nodes[ref.split('.')[0]]
    if (node.type !== 'table.Prepare@1' && node.type !== 'table.Split@1') break
    if (node.params?.target) inherited ??= targetValue(targetNames(node.params.target))
    if (node.type === 'table.Split@1') break
    upstream = ref.split('.')[0]
    ref = node.inputs?.data
  }
  return { upstream, inherited }
}

// 自动评估时按模型的标签配对。手选「分类」仍可单独评估一对列。
export function evaluationLabels(graph: Workflow, id: string, source?: ColumnResult) {
  const block = graph.nodes[id]
  if (block.type !== 'table.Evaluate@1' || (block.params?.task ?? 'auto') !== 'auto') return
  if (source) return source.labels
  const data = block.inputs?.data
  if (typeof data !== 'string') return
  const [key, output] = data.split('.')
  const train = graph.nodes[key]
  if (train?.type !== 'table.Fit@1' || output !== 'predictions' || train.params?.task !== 'multilabel') return
  return targetNames(train.params.target || targetContext(graph, key).inherited)
}
