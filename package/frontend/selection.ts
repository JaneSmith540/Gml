import { addGroup, children, descendants, mapInterface } from './groups.ts'
import { boxes, height, offsetFor, positions, type Measure } from './placement.ts'
import { cardWidth, cardHeight, columnStep } from './starter.ts'
import { connect, removeBlocks, uniqueConnection, type Catalog, type Point, type Workflow } from './workflow.ts'

export function copyPieces(graph: Workflow, ids: string[]): Workflow {
  const selected = descendants(graph, ids)
  const outside = Object.keys(graph.nodes).filter(id => !selected.has(id))
  // 在子画布复制成员时，不把所在的上层组合也带到目标画布。
  const groups = Object.fromEntries(Object.entries(graph.groups ?? {}).filter(([id]) => selected.has(id)))
  const fragment = removeBlocks({ ...graph, groups, layout: positions(graph) }, outside)
  delete fragment.comments
  return structuredClone(fragment)
}

function nextId(id: string, taken: Set<string>) {
  const stem = Array.from(id.replace(/\d+$/, '') || 'piece')
  for (let i = 2; ; i++) {
    const suffix = String(i)
    const candidate = stem.slice(0, 64 - suffix.length).join('') + suffix
    if (!taken.has(candidate)) return candidate
  }
}

function insertInto(graph: Workflow, ids: string[], scope?: string): Workflow {
  if (!scope) return graph
  const members = [...children(graph, scope), ...ids]
  return { ...graph, groups: { ...graph.groups, [scope]: { ...graph.groups![scope], members } } }
}

export function addPiece(graph: Workflow, catalog: Catalog, type: string, center: Point, source?: string, at?: Point, scope?: string, measure?: Measure) {
  const point = at ?? center
  let origin = { x: point.x - cardWidth / 2, y: point.y - cardHeight / 2 }
  // 首块拼图跟随组合的位置，解除封装后仍在同一处。
  const parent = scope && graph.groups?.[scope]
  if (!at && parent && !parent.members.length) origin = { x: parent.x, y: parent.y }
  if (type === 'group') return addGroup(graph, origin, scope, measure)
  if (Object.keys(graph.nodes).length >= 256) throw Error('工作流最多包含 256 块拼图。')
  const stem = type.split('.')[1].split('@')[0].toLowerCase()
  let id = stem
  for (let n = 2; Object.hasOwn(graph.nodes, id) || Object.hasOwn(graph.groups ?? {}, id); n++) id = stem + n
  const layer = children(graph, scope)
  const ports = !at && source && layer.includes(source) && Object.hasOwn(graph.nodes, source)
    ? uniqueConnection(catalog[graph.nodes[source].type], catalog[type]) : undefined
  if (ports && source) {
    const from = positions(graph)[source]
    origin = { x: from.x + columnStep, y: from.y }
  }
  if (!at || graph.groups) {
    origin = offsetFor([{ x: 0, y: 0, height: height({ type }) }], boxes(graph, layer, measure?.(graph, scope)), origin)
  }
  const next = insertInto({
    ...graph, nodes: { ...graph.nodes, [id]: { type } }, layout: { ...graph.layout, [id]: origin },
  }, [id], scope)
  return { id, graph: ports && source ? connect(next, catalog, { source, target: id, ...ports }) : next }
}

export function pastePieces(graph: Workflow, fragment: Workflow, point?: Point, scope?: string, measure?: Measure) {
  const ids = Object.keys(fragment.nodes)
  const groupIds = Object.keys(fragment.groups ?? {})
  if (!ids.length && !groupIds.length) return { graph, ids: [] }
  if (Object.keys(graph.nodes).length + ids.length > 256) throw Error('工作流最多包含 256 块拼图，请减少要粘贴的数量。')
  if (Object.keys(graph.groups ?? {}).length + groupIds.length > 256) throw Error('工作流最多包含 256 个组合拼图。')

  // 预留不冲突的原 ID，再一次性重写组内引用。被引用的拼图可能排在下游之后。
  const taken = new Set([...Object.keys(graph.nodes), ...Object.keys(graph.groups ?? {})])
  const incoming = [...ids, ...groupIds]
  const reserved = new Set([...taken, ...incoming])
  const mapping = new Map<string, string>()
  for (const id of incoming) {
    const key = taken.has(id) ? nextId(id, reserved) : id
    mapping.set(id, key)
    reserved.add(key)
  }
  function remap(ref: string) {
    const id = ref.split('.')[0]
    return mapping.get(id)! + ref.slice(id.length)
  }

  const nodes = { ...graph.nodes }
  const layout = positions(graph)
  const from = { ...positions(fragment), ...fragment.groups }
  const roots = children(fragment)
  const incomingBoxes = boxes(fragment, roots, measure?.(fragment))
  const existing = boxes(graph, children(graph, scope), measure?.(graph, scope))
  const offset = offsetFor(incomingBoxes, existing, point, Object.values(from))
  const at = (id: string) => ({ x: from[id].x + offset.x, y: from[id].y + offset.y })
  for (const id of ids) {
    const block = structuredClone(fragment.nodes[id])
    if (block.inputs) {
      for (const [port, ref] of Object.entries(block.inputs)) {
        block.inputs[port] = Array.isArray(ref) ? ref.map(remap) : remap(ref)
      }
    }
    nodes[remap(id)] = block
    layout[remap(id)] = at(id)
  }
  const next = { ...graph, nodes, layout }
  if (fragment.groups) {
    next.groups = { ...graph.groups }
    for (const [id, group] of Object.entries(fragment.groups)) {
      next.groups[remap(id)] = mapInterface({ ...group, ...at(id), members: group.members.map(remap) }, remap)
    }
  }
  const pasted = roots.map(remap)
  return { graph: insertInto(next, pasted, scope), ids: pasted }
}
