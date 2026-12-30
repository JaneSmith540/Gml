import { inputKey, legacyTask, type SearchCatalog, type SearchModel } from './algorithmSearch.ts'
import type { Block, Param, Piece } from './workflow'

export type Estimator = SearchModel & {
  maxDepth: boolean
  requirement?: string
  fields: Fields
}

export type ModelField = {
  label?: string
  default: unknown
  choices?: (string | boolean | null)[]
  number?: 'int' | 'float' | 'both'
  min?: number
  max?: number
  minOpen?: boolean
  maxOpen?: boolean
  defaultFraction?: boolean
  list?: boolean
  quantiles?: 'one' | 'many'
}

export type ModelCatalog = {
  estimators?: Record<string, Estimator>
  searchCatalog?: SearchCatalog
  inputModalities?: string[]
  shortcuts?: Record<string, Record<string, string>>
  linearIterations?: number
}

export type Fields = Record<string, ModelField>

// 细分任务决定模型能否使用，执行类型只用于查找对应的常用算法。
function executionFor(catalog: ModelCatalog, task: string) {
  return catalog.searchCatalog?.execution[task] ?? task
}

// 同一模型用于不同任务时，保留它的专用参数。
export function shortcutModel(catalog: ModelCatalog, algorithm: string, task: string) {
  return catalog.shortcuts?.[executionFor(catalog, task)]?.[algorithm]
}

// 读取旧工作流时，先把组合任务还原为任务和输入。浏览和编辑其他参数时不改原文件。
function trainingInput(catalog: ModelCatalog, rawTask: string) {
  const search = catalog.searchCatalog
  const preset = search?.taskDefaults?.[rawTask]
  const task = preset ? executionFor(catalog, rawTask) : rawTask
  const modalities = catalog.inputModalities ?? preset?.modalities ?? ['tabular']
  const key = inputKey({ modalities })
  const input = search?.inputs?.find(item => inputKey(item) === key)
  return { task, modalities, key, algorithm: input?.defaults[task] }
}

function supports(model: Estimator, task: string, input: string) {
  if (inputKey(model) !== input) return false
  // 自动判断只处理单列目标。只能同时拟合多列的模型须先选多标签分类或多目标回归。
  if (task === 'auto') return model.task === 'classification' || model.task === 'regression'
  return model.task === task || model.tasks.includes(task)
}

// 让搜索、最近使用、任务标签和常用选项都从同一份可选目录中取值。
export function algorithmOptions(catalog: ModelCatalog & Param, rawTask: string, define = false) {
  const { estimators = {}, options = [] } = catalog
  if (define) return { estimators, options }
  const { task, key: input } = trainingInput(catalog, rawTask)
  const models: Record<string, Estimator> = {}
  for (const [key, model] of Object.entries(estimators)) {
    if (!supports(model, task, input)) continue
    if (task === 'auto') {
      models[key] = model
      continue
    }
    const tasks = model.tasks.includes(task) ? [task] :
      model.tasks.filter(key => executionFor(catalog, key) === task)
    models[key] = { ...model, tasks }
  }
  if (task === 'auto') return { estimators: models, options: options.filter(key => !estimators[key] || models[key]) }
  const aliases = catalog.shortcuts?.[executionFor(catalog, task)]
  return { estimators: models, options: options.filter(key => models[aliases?.[key] ?? key]) }
}

export function taskConflict(catalog: ModelCatalog, algorithm: string, rawTask: string) {
  const { task, key: input } = trainingInput(catalog, rawTask)
  const execution = executionFor(catalog, task)
  const key = shortcutModel(catalog, algorithm, task) ?? algorithm
  const model = catalog.estimators?.[key]
  if (model ? supports(model, task, input) : task === 'auto') return
  const search = catalog.searchCatalog
  const legacy = model && search && legacyTask(search, model)
  if (legacy) return search.tasks[legacy]
  // 常用算法不一定覆盖全部任务。例如决策树和随机森林没有分位数回归的快捷项。
  // 多标签分类也属于分类。此时列出可用的具体任务，避免笼统地提示「只适用于分类」。
  const specific = model && (model.task === execution || model.tasks.includes(model.task) ||
    task === 'multilabel' || !model.modalities.includes('tabular'))
  const tasks = model
    ? (specific ? model.tasks : [model.task])
    : Object.keys(catalog.shortcuts ?? {}).filter(kind => catalog.shortcuts?.[kind][algorithm])
  if (!tasks.length) return
  const prefix = model && inputKey(model) === 'tabular' && input !== 'tabular' ? '表格输入的' : ''
  return prefix + tasks.map(key => search?.tasks[key] ?? key).join('、')
}

export function modelSelection(block: Block, piece: Piece) {
  const train = block.type === 'table.Fit@1'
  const rawTask = String(block.params?.task ?? piece.params.task?.default ?? 'auto')
  const inputs = block.params?.modalities
  const original: (Param & ModelCatalog) | undefined = piece.params.algorithm
  const inputModalities = Array.isArray(inputs) ? inputs : original?.searchCatalog?.taskDefaults?.[rawTask]?.modalities
  const field = train && original && inputModalities ? { ...original, inputModalities } : original
  const selection = trainingInput(field ?? {}, rawTask)
  const algorithm = String(block.params?.algorithm ?? (train ? selection.algorithm : undefined) ?? field?.default)
  return { field, task: selection.task, modalities: selection.modalities, algorithm }
}

// 新任务支持原输入时保留输入。否则恢复该任务的默认输入，避免保存无效组合。
export function trainingParams(block: Block, piece: Piece, name: string, value: unknown) {
  const { field, task, modalities, algorithm } = modelSelection(block, piece)
  const params: Record<string, unknown> = { ...block.params, task: name === 'task' ? String(value) : task }
  const requested = name === 'modalities' && Array.isArray(value) ? value : modalities
  const next = trainingInput({ ...field, inputModalities: requested }, String(params.task))
  if (!next.algorithm || next.key === 'tabular' || next.key === 'time_series') delete params.modalities
  else params.modalities = requested
  // 调过参的默认算法不能偷偷换成其他模型。保留原选择，由用户处理冲突。
  if (!params.algorithm && params.kwargs && Object.keys(params.kwargs).length &&
      modelSelection({ ...block, params }, piece).algorithm !== algorithm) params.algorithm = algorithm
  return params
}

// 模型定义和单块训练共用模型表单。接入定义后，训练拼图的本地设置仅供断开时恢复。
export function modelContext(block: Block, piece: Piece) {
  const train = block.type === 'table.Fit@1'
  const define = block.type === 'model.Define@1'
  const linked = train && !!block.inputs?.definition
  const editable = define || (train && !linked)
  const { field, algorithm, task, modalities } = modelSelection(block, piece)
  const conflict = train && field && taskConflict(field, algorithm, task)
  const forecast = train && task === 'forecasting'
  const model = field?.estimators?.[algorithm]
  function visible(name: string) {
    if (train && name === 'text_column') return modalities.includes('text')
    if (train && name === 'image_column') return modalities.includes('image')
    if (train && ['time_column', 'series_column', 'covariate_column', 'horizon'].includes(name)) return forecast
    if (train && name === 'exclude' && !modalities.includes('tabular')) return false
    if (forecast && name === 'oof_folds') return false
    if (forecast || (define && model?.task === 'forecasting')) {
      if (name === 'seed' || name === 'max_depth') return false
      if (name === 'kwargs' && model && !Object.keys(model.fields).length && !block.params?.kwargs) return false
    }
    if (linked && name === 'algorithm') return false
    if ((linked || conflict) && ['seed', 'max_depth', 'kwargs'].includes(name)) return false
    if (!editable || name !== 'max_depth') return true
    return algorithm === 'tree' || algorithm === 'forest' || !!model?.maxDepth
  }
  return { train, define, field, algorithm, task, modalities, editable, visible }
}

export function modelFields(catalog: ModelCatalog, algorithm: string, task: string, define = false): Fields {
  const { estimators, shortcuts, linearIterations } = catalog
  if (!estimators || (!define && taskConflict(catalog, algorithm, task))) return {}
  function settings(name: string): Fields {
    const model = estimators?.[name]
    if (!model) return {}
    const fields = model.fields
    // 典型成分数量不能超过目标列数。独立模型定义保留多目标配置。
    if (!define && task !== 'multioutput' && ['CCA', 'PLSCanonical'].includes(name) && fields.n_components) {
      return { ...fields, n_components: { ...fields.n_components, max: 1 } }
    }
    if (model.tasks.includes('quantile') && fields.quantile) {
      const quantiles = task === 'quantile' || define ? 'many' : 'one'
      return { ...fields, quantile: { ...fields.quantile, quantiles } }
    }
    return fields
  }
  if (Object.hasOwn(estimators, algorithm)) return settings(algorithm)
  function shortcut(kind: string): Fields {
    const name = shortcuts?.[kind]?.[algorithm]
    if (!name) return {}
    const fields = settings(name)
    // 常用的线性模型沿用 GML 已有的迭代次数设置。
    if (algorithm === 'linear' && name === shortcuts?.classification?.linear && fields.max_iter) {
      return { ...fields, max_iter: { ...fields.max_iter, default: linearIterations } }
    }
    return fields
  }
  if (task !== 'auto') return shortcut(executionFor(catalog, task))
  // 任务尚未确定时，只展示两种任务的取值范围和默认值都相同的参数。
  const regression = shortcut('regression')
  return Object.fromEntries(Object.entries(shortcut('classification')).filter(([key, field]) =>
    JSON.stringify(field) === JSON.stringify(regression[key])))
}

export function relevant(name: string, kernel: unknown, criterion?: unknown) {
  if (name === 'n_neighbors') return kernel !== 'rbf'
  if (name === 'threshold') return criterion !== 'k_best'
  if (name === 'k_best') return criterion !== 'threshold'
  if (name === 'degree') return kernel === 'poly' || kernel === 'polynomial'
  if (name === 'coef0') return kernel === 'poly' || kernel === 'polynomial' || kernel === 'sigmoid'
  if (name === 'gamma') return kernel !== 'linear' && kernel !== 'cosine' && kernel !== 'knn'
  return true
}

export function parseNumbers(text: string, field: ModelField) {
  const parts = field.list || field.quantiles ? text.split(/[,，]/) : [text]
  const values = parts.map(Number)
  if (parts.some(part => !part.trim()) || !values.every(Number.isFinite)) {
    return { error: field.list || field.quantiles === 'many' ? '请用逗号分隔数字。' : '请填写数字。' }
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
  if (field.quantiles) {
    if (values.length === 1) return { value: values[0] }
    if (field.quantiles === 'one') return { error: '要填写多个分位数，请将预测任务切换到「分位数回归」。' }
    if (new Set(values).size !== values.length) return { error: '分位数不能重复。' }
    return { value: values }
  }
  return { value: field.list ? values : values[0] }
}
