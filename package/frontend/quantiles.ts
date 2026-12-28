import type { Workflow } from './workflow'

export function quantileWarning(task: string, algorithm: string, options: unknown) {
  if (task === 'quantile' || !options || typeof options !== 'object' || !('quantile' in options)) return
  if (algorithm === 'linear') return '线性模型的分位数参数只适用于「分位数回归」。请切换预测任务，或移除该参数。'
  if (Array.isArray(options.quantile)) return '请将预测任务切换到「分位数回归」，或只填写一个分位数。'
}

// 未运行时只认明确连接的分位数预测出口，读取列后以表中的声明为准。
export function quantileColumns(graph: Workflow, id: string, name: string, source?: { quantileColumns?: string[] }) {
  const block = graph.nodes[id]
  if (block.type !== 'table.Evaluate@1' || name !== 'predicted') return
  if (source) return source.quantileColumns
  const data = block.inputs?.data
  if (typeof data !== 'string') return
  const [key, output] = data.split('.')
  const node = graph.nodes[key]
  if (node?.type === 'table.Fit@1' && output === 'predictions' && node.params?.task === 'quantile') return []
}
