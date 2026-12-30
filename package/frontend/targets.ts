import type { Workflow } from './workflow'

export type ColumnResult = {
  columns: string[]
  numericColumns?: string[]
  rawColumns?: string[]
  target?: string | string[]
  defaultTarget?: string
  quantileColumns?: string[]
  task?: string
  labels?: string[]
}

export function needsMultipleTargets(task: unknown): task is 'multilabel' | 'multioutput' {
  return task === 'multilabel' || task === 'multioutput'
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
    const [key, output] = ref.split('.')
    const node = graph.nodes[key]
    // 提取特征的数值表只含特征，只有默认出口和 prepared 保留原始目标。
    if (node.type === 'table.ExtractFeatures@1') {
      if (output && output !== 'prepared') break
    } else if (node.type !== 'table.Prepare@1' && node.type !== 'table.Split@1') break
    if (node.params?.target) inherited ??= targetValue(targetNames(node.params.target))
    if (node.type === 'table.Split@1') break
    upstream = key
    ref = node.inputs?.data
  }
  return { upstream, inherited }
}

// 自动评估时按目标名称配对。手选「分类」或「回归」仍可单独评估一对列。
export function evaluationTargets(graph: Workflow, id: string, source?: ColumnResult) {
  const block = graph.nodes[id]
  if (block.type !== 'table.Evaluate@1' || (block.params?.task ?? 'auto') !== 'auto') return
  if (source) {
    // 早期预测表只有多标签分类携带 labels。
    const task = source.task ?? 'multilabel'
    if (source.labels && needsMultipleTargets(task)) return { task, labels: source.labels }
    return
  }
  const data = block.inputs?.data
  if (typeof data !== 'string') return
  const [key, output] = data.split('.')
  const train = graph.nodes[key]
  const task = train?.params?.task
  if (train?.type !== 'table.Fit@1' || output !== 'predictions' || !needsMultipleTargets(task)) return
  return { task, labels: targetNames(train.params?.target || targetContext(graph, key).inherited) }
}
