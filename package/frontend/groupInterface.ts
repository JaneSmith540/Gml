import { leafIds, parents } from './groups.ts'
import type { Catalog, GroupInterface, Link, Param, Piece, Workflow } from './workflow.ts'

export type Choice = {
  key: string
  owner: string
  label: string
  auto: boolean
  connected?: boolean
}

export type Choices = Record<keyof GroupInterface, Choice[]>

export function isPublic(item: Choice, value?: string | null) {
  return item.connected || (value === undefined ? item.auto : value !== null)
}

// 同一出口可能同时接到组内和组外。记录每条线实际穿过的组合边界。
export function outputConnections(links: Link[], parent: Map<string, string>) {
  const connections = new Map<string, Set<string>>()
  for (const { source, output, target } of links) {
    if (!parent.has(source)) continue
    const key = source + '.' + output
    const outside = connections.get(key) ?? new Set<string>()
    connections.set(key, outside)
    const containers = new Set<string>()
    for (let id = parent.get(target); id; id = parent.get(id)) containers.add(id)
    for (let id = parent.get(source); id && !containers.has(id); id = parent.get(id)) outside.add(id)
  }
  return connections
}

// 逐层应用内层的公开范围。外层可以再缩小范围或改名，不能绕过内层的隐藏设置。
export function portChoice(
  graph: Workflow, parent: Map<string, string>, id: string, direction: 'inputs' | 'outputs',
  owner: string, key: string, label: string, connections?: Set<string>, incoming = false,
): Choice | undefined {
  for (let layer = parent.get(owner); layer; layer = parent.get(layer)) {
    const connected = incoming || !!connections?.has(layer)
    // 已指定的模型可同时供组内预测和组外调用，新增组内连线时仍保留出口。
    const model = direction === 'outputs' && graph.groups![layer].modelOutput === key
    const item = { key, owner, label, connected, auto: connected || !connections || model }
    if (layer === id) return item
    const alias = graph.groups![layer].interface?.[direction]?.[key]
    if (!isPublic(item, alias)) return
    if (alias) label = alias
  }
}

type Available = (graph: Workflow, id: string, piece: Piece) => Record<string, Param>

export function parameterChoices(graph: Workflow, catalog: Catalog, id: string, available: Available) {
  const result: Choice[] = []
  const parent = parents(graph)
  for (const owner of leafIds(graph, [id])) {
    const block = graph.nodes[owner]
    const piece = catalog[block.type]
    for (const [name, field] of Object.entries(available(graph, owner, piece))) {
      const key = owner + '.' + name
      let label: string | undefined = field.label
      for (let layer = parent.get(owner); layer && layer !== id; layer = parent.get(layer)) {
        label = graph.groups![layer].interface?.params?.[key]
        if (!label) break
      }
      if (label) result.push({ key, owner, label, auto: false })
    }
  }
  return result
}

export function publishedFields(items: Choice[], settings?: GroupInterface) {
  const fields = new Map<string, Record<string, string>>()
  for (const { owner, key } of items) {
    const label = settings?.params?.[key]
    if (!label) continue
    if (!fields.has(owner)) fields.set(owner, {})
    fields.get(owner)![key.slice(owner.length + 1)] = label
  }
  return fields
}
