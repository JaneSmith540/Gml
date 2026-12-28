import type { SearchCatalog, SearchModel } from './algorithmSearch'
import type { Block, Catalog, Param, Workflow } from './workflow'

export type Estimator = SearchModel & {
  maxDepth: boolean
  fields: Fields
  parameters: string[]
}

export type AlgorithmCatalog = SearchCatalog & {
  execution: Record<string, string | null>
}

export type ModelField = {
  default: unknown
  choices?: (string | boolean | null)[]
  number?: 'int' | 'float' | 'both'
  min?: number
  max?: number
  minOpen?: boolean
  maxOpen?: boolean
  defaultFraction?: boolean
  list?: boolean
}

export type ModelCatalog = {
  estimators?: Record<string, Estimator>
  searchCatalog?: AlgorithmCatalog
  shortcuts?: Record<string, Record<string, string>>
  linearIterations?: number
}

export type Fields = Record<string, ModelField>

// 「配置模型」只读上游的算法。「训练模型」可直接接算法，也可接一份配置。
export function modelInput(graph: Workflow, block: Block, catalog: Catalog) {
  const ref = block.inputs?.definition
  if (typeof ref !== 'string' || !['model.Configure@1', 'table.Fit@1'].includes(block.type)) return
  const id = ref.split('.')[0]
  const source = graph.nodes[id]
  const selection = source.type === 'model.Configure@1' ? source.inputs?.definition : ref
  const define = typeof selection === 'string' ? graph.nodes[selection.split('.')[0]] : undefined
  const field: (Param & ModelCatalog) | undefined = define?.type === 'model.Define@1'
    ? catalog[define.type].params.algorithm : undefined
  const algorithm = field ? String(define?.params?.algorithm ?? field.default) : ''
  return { id, source, field, algorithm }
}

// 详情和组合拼图共用这条规则。接入模型定义时，训练拼图保留本地参数，断开后恢复。
export function modelContext(graph: Workflow, block: Block, catalog: Catalog) {
  const train = block.type === 'table.Fit@1'
  const configure = block.type === 'model.Configure@1'
  const model = modelInput(graph, block, catalog)
  const field: (Param & ModelCatalog) | undefined = model ? model.field : catalog[block.type].params.algorithm
  const algorithm = model?.algorithm ?? String(block.params?.algorithm ?? field?.default)
  const editable = configure || (train && !model)
  function visible(name: string) {
    if (train && model && ['algorithm', 'seed', 'max_depth', 'kwargs'].includes(name)) return false
    if (!editable || name !== 'max_depth') return true
    return algorithm === 'tree' || algorithm === 'forest' || !!field?.estimators?.[algorithm]?.maxDepth
  }
  return { train, configure, model, field, algorithm, editable, visible }
}

// 额外 JSON 允许填写表单未展示的参数。任务未定时，常用算法可能指向多个模型。
export function unsupportedOptions(catalog: ModelCatalog, algorithm: string, task: string, options: object) {
  const { estimators, shortcuts } = catalog
  if (!estimators) return []
  const names = Object.hasOwn(estimators, algorithm) ? [algorithm] :
    Object.entries(shortcuts ?? {}).filter(([key]) => task === 'auto' || task === key)
      .map(([, choices]) => choices[algorithm])
  const candidates = names.map(name => estimators[name]?.parameters).filter(Boolean)
  const keys = Object.keys(options)
  if (!candidates.length || candidates.some(params => keys.every(key => params.includes(key)))) return []
  // 先指出拼写错误。若分类和回归专用参数混在一起，只列出无法共用的部分。
  const unknown = keys.filter(key => !candidates.some(params => params.includes(key)))
  return unknown.length ? unknown : keys.filter(key => !candidates.every(params => params.includes(key)))
}

export function modelFields(catalog: ModelCatalog, algorithm: string, task: string): Fields {
  const { estimators, shortcuts, linearIterations } = catalog
  if (!estimators) return {}
  if (Object.hasOwn(estimators, algorithm)) return estimators[algorithm].fields
  function shortcut(kind: string): Fields {
    const name = shortcuts?.[kind]?.[algorithm]
    const fields = name && estimators?.[name]?.fields
    if (!fields) return {}
    // 常用的线性模型沿用 GML 已有的迭代次数设置。
    if (algorithm === 'linear' && kind === 'classification' && fields.max_iter) {
      return { ...fields, max_iter: { ...fields.max_iter, default: linearIterations } }
    }
    return fields
  }
  if (task !== 'auto') return shortcut(task)
  // 任务尚未确定时，只展示两种任务的取值范围和默认值都相同的参数。
  const regression = shortcut('regression')
  return Object.fromEntries(Object.entries(shortcut('classification')).filter(([key, field]) =>
    JSON.stringify(field) === JSON.stringify(regression[key])))
}

export function relevant(name: string, kernel: unknown) {
  if (name === 'degree') return kernel === 'poly' || kernel === 'polynomial'
  if (name === 'coef0') return kernel === 'poly' || kernel === 'polynomial' || kernel === 'sigmoid'
  if (name === 'gamma') return kernel !== 'linear' && kernel !== 'cosine'
  return true
}

export function parseNumbers(text: string, field: ModelField) {
  const parts = field.list ? text.split(/[,，]/) : [text]
  const values = parts.map(Number)
  if (parts.some(part => !part.trim()) || !values.every(Number.isFinite)) {
    return { error: field.list ? '请用逗号分隔数字。' : '请填写数字。' }
  }
  const { min, max, minOpen, maxOpen, number } = field
  for (const n of values) {
    if (number === 'both' && n > 0 && n < 1) continue
    if (number !== 'float' && !Number.isSafeInteger(n)) {
      return { error: number === 'both' ? '请填写整数或 0 到 1 之间的小数。' : '请填写整数。' }
    }
    if (min !== undefined && (minOpen ? n <= min : n < min)) {
      return { error: `数值须${minOpen ? '大于' : '不小于'} ${min}。` }
    }
    if (max !== undefined && (maxOpen ? n >= max : n > max)) {
      return { error: `数值须${maxOpen ? '小于' : '不大于'} ${max}。` }
    }
  }
  return { value: field.list ? values : values[0] }
}
