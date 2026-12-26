export type SearchModel = {
  task: string
  tasks: string[]
  aliases: string[]
  group: string
  modalities: string[]
  provider: string
  learningMode: string
}

export type SearchCatalog = {
  tasks: Record<string, string>
  modalities: Record<string, string>
  providers: Record<string, string>
  learningModes: Record<string, string>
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
  // 只有已接入的任务才用作筛选词。例如 quantile 仍能找到 QuantileRegressor。
  const taskWords = new Map<string, string>()
  for (const task of new Set(Object.values(models).flatMap(model => [model.task, ...model.tasks]))) {
    taskWords.set(normalize(task), task)
    taskWords.set(normalize(catalog.tasks[task]), task)
  }
  const exact: string[] = [], others: string[] = []
  for (const key of keys) {
    const model = models[key]
    const tasks = model ? [model.task, ...model.tasks] : []
    const names = [key, labels[key] ?? key, ...(model?.aliases ?? [])].map(normalize)
    // 完整的类名、中文名和缩写优先，同一组内保留目录顺序。
    if (names.includes(needle)) {
      exact.push(key)
      continue
    }
    const extra = model ? [
      model.group,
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
