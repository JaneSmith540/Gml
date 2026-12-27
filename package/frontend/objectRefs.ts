import type { Block, Workflow } from './workflow.ts'

export type ObjectEntry = {
  id: string
  kind: 'data' | 'model'
  family: string
  name: string
  version: number
  alias?: string
  source: string
  output: string
  algorithm?: string
  custom?: boolean
  definitionVersion?: number
  rows?: number
  columns?: number
}

export function mirrorKind(type: string) {
  if (type === 'object.Data@1') return 'data'
  if (type === 'object.Model@1') return 'model'
}

export function objectVersion(entry: ObjectEntry) {
  return 'v' + entry.version + (entry.alias ? ' · ' + entry.alias : '')
}

export function objectLabel(entry: ObjectEntry) {
  return entry.name + ' · ' + objectVersion(entry)
}

export function mirrorEntry(block: Block, objects: ObjectEntry[]) {
  const kind = mirrorKind(block.type)
  return kind && objects.find(item => item.id === block.params?.object_id && item.kind === kind)
}

export function objectFamilies(objects: ObjectEntry[], kind: ObjectEntry['kind'], search: string) {
  const families = new Map<string, ObjectEntry[]>()
  const text = search.trim().toLowerCase()
  for (const entry of objects) {
    if (entry.kind !== kind) continue
    if (![objectLabel(entry), entry.output, entry.algorithm, entry.source].join(' ').toLowerCase().includes(text)) continue
    const versions = families.get(entry.family) ?? []
    versions.unshift(entry)
    families.set(entry.family, versions)
  }
  return [...families.values()]
}

// 只给界面补上对象名。工作流保留镜像自己的标题和对象 ID，改名不改变缓存键。
export function displayGraph(graph: Workflow, objects: ObjectEntry[]): Workflow {
  const nodes = { ...graph.nodes }
  for (const [id, block] of Object.entries(nodes)) {
    if (!mirrorKind(block.type) || block.name) continue
    const item = mirrorEntry(block, objects)
    if (item) nodes[id] = { ...block, name: item.name }
  }
  return { ...graph, nodes }
}
