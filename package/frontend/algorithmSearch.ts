export type SearchModel = {
  task: string
  tasks: string[]
  aliases: string[]
  group: string
  modalities: string[]
  provider: string
  learningMode: string
}

export type TrainingInput = { modalities: string[]; defaults: Record<string, string> }

export type SearchCatalog = {
  inputs: TrainingInput[]
  taskDefaults?: Record<string, { modalities: string[]; algorithm: string }>
  taskPieces?: Record<string, string>
  execution: Record<string, string | null>
  tasks: Record<string, string>
  modalities: Record<string, string>
  providers: Record<string, string>
  learningModes: Record<string, string>
}

// 图文模型同时接收两种输入。匹配时忽略顺序，不按单项拆开匹配。
export function inputKey({ modalities }: { modalities: string[] }) {
  return [...modalities].sort().join('+')
}

// 旧的组合任务名称保留为搜索词和兼容提示。任务筛选始终使用模型声明的任务。
export function legacyTask(catalog: SearchCatalog, model: SearchModel) {
  if (model.modalities.includes('tabular')) return
  return Object.entries(catalog.taskDefaults ?? {}).find(([id, preset]) =>
    catalog.execution[id] === model.task && inputKey(preset) === inputKey(model))?.[0]
}

function normalize(text: string) {
  return text.toLowerCase().replace(/[\s_-]/g, '')
}

function terms(keys: string[], labels: Record<string, string>) {
  return keys.flatMap(key => [key, labels[key] ?? ''])
}

export function searchAlgorithms(
  keys: string[], query: string, labels: Record<string, string>,
  models: Record<string, SearchModel>, catalog: SearchCatalog,
): string[] {
  const needle = normalize(query)
  if (!needle) return keys
  const words = query.trim().split(/\s+/).map(normalize)
  // 从完整目录识别已接入的任务。即使已限定分类，「回归」也不能搜出逻辑回归。
  const taskWords = new Map<string, string>()
  for (const [key, execution] of Object.entries(catalog.execution)) {
    if (!execution) continue
    for (const task of [key, execution]) {
      taskWords.set(normalize(task), task)
      taskWords.set(normalize(catalog.tasks[task]), task)
    }
  }
  const exact: string[] = [], others: string[] = []
  for (const key of keys) {
    const model = models[key]
    const tasks = model ? model.tasks.flatMap(key => [key, catalog.execution[key] ?? model.task]) : []
    const legacy = model && legacyTask(catalog, model)
    if (legacy) tasks.push(legacy)
    const names = [key, labels[key] ?? key, ...(model?.aliases ?? [])].map(normalize)
    // 完整的类名、中文名和缩写优先，同一组内保留目录顺序。
    if (names.includes(needle)) {
      exact.push(key)
      continue
    }
    const extra = model ? [
      model.group, inputKey(model), model.modalities.map(key => catalog.modalities[key]).join('+'),
      ...terms(tasks, catalog.tasks),
      ...terms(model.modalities, catalog.modalities),
      ...terms([model.provider], catalog.providers),
      ...terms([model.learningMode], catalog.learningModes),
    ] : []
    const text = [...names, ...extra.map(normalize)].join(' ')
    if (words.every((word, index) => {
      const task = taskWords.get(word)
      if (!task) return text.includes(word)
      // 「回归」筛掉逻辑回归，但保留名称中的连续词，如 sklearn logistic regression。
      return tasks.includes(task) || (index > 0 && names.some(name => name.includes(words[index - 1] + word)))
    })) others.push(key)
  }
  return [...exact, ...others]
}
