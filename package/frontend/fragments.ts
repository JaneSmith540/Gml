import { children, mapInterface } from './groups.ts'
import { positions } from './placement.ts'
import type { Group, Point, Workflow } from './workflow.ts'

export function pieceIds(graph: Workflow) {
  return [...Object.keys(graph.nodes), ...Object.keys(graph.groups ?? {})]
}

function nextId(id: string, taken: Set<string>) {
  const stem = Array.from(id.replace(/\d+$/, '') || 'piece')
  for (let i = 2; ; i++) {
    const suffix = String(i)
    const candidate = stem.slice(0, 64 - suffix.length).join('') + suffix
    if (!taken.has(candidate)) return candidate
  }
}

// 先预留已有绑定和不冲突的 ID，再分配新 ID。切换版本时不能让新成员顶替已删除的成员。
export function allocateIds(fragment: Workflow, taken: Set<string>, bound = new Map<string, string>()) {
  const ids = pieceIds(fragment)
  const reserved = new Set([...taken, ...ids, ...bound.values()])
  const mapping = new Map<string, string>()
  for (const id of ids) {
    const key = bound.get(id) ?? (taken.has(id) ? nextId(id, reserved) : id)
    mapping.set(id, key)
    reserved.add(key)
  }
  return mapping
}

// 普通复制、保存定义和新建调用都要同步改写连线、层级、公开项和嵌套调用的实例 ID。
export function remapPieces(fragment: Workflow, mapping: Map<string, string>, offset: Point = { x: 0, y: 0 }) {
  function remap(ref: string) {
    const id = ref.split('.')[0]
    return mapping.get(id)! + ref.slice(id.length)
  }
  const shift = ({ x, y }: Point) => ({ x: x + offset.x, y: y + offset.y })
  const nodes: Workflow['nodes'] = {}
  const layout: Record<string, Point> = {}
  const from = positions(fragment)
  for (const [id, block] of Object.entries(structuredClone(fragment.nodes))) {
    if (block.inputs) {
      for (const [port, ref] of Object.entries(block.inputs)) {
        block.inputs[port] = Array.isArray(ref) ? ref.map(remap) : remap(ref)
      }
    }
    nodes[remap(id)] = block
    layout[remap(id)] = shift(from[id])
  }
  const groups: Record<string, Group> = {}
  for (const [id, group] of Object.entries(fragment.groups ?? {})) {
    const next = mapInterface({ ...group, ...shift(group), members: group.members.map(remap) }, remap)
    if (group.call) {
      const bindings = Object.entries(group.call.bindings).map(([key, value]) => [key, remap(value)])
      next.call = { ...group.call, bindings: Object.fromEntries(bindings) }
    }
    groups[remap(id)] = next
  }
  return { nodes, layout, groups }
}

export function callFragment(graph: Workflow, definition: string, version?: number): Workflow {
  if (!Object.hasOwn(graph.definitions ?? {}, definition)) throw Error('找不到组合定义，请重新打开拼图库。')
  const { versions } = graph.definitions![definition]
  version ??= versions.length
  const fragment = versions[version - 1]
  if (!fragment) throw Error('找不到选中的定义版本，请重新选择。')
  const [root] = children(fragment)
  const bindings = Object.fromEntries(pieceIds(fragment).map(key => [key, key]))
  const group = { ...fragment.groups![root], call: { definition, version, bindings } }
  return { ...fragment, groups: { ...fragment.groups, [root]: group } }
}

// 剪贴板只携带选中调用所需的定义，包括每个版本中引用的其他定义。
export function dependencies(fragment: Workflow, definitions: Workflow['definitions']) {
  const ids = new Set<string>()
  function collect(graph: Workflow) {
    for (const { call } of Object.values(graph.groups ?? {})) {
      if (call) ids.add(call.definition)
    }
  }
  collect(fragment)
  for (const id of ids) definitions![id].versions.forEach(collect)
  return ids.size ? Object.fromEntries([...ids].map(id => [id, definitions![id]])) : undefined
}

export function mergeDefinitions(graph: Workflow, fragment: Workflow) {
  const definitions = { ...graph.definitions }
  for (const [id, item] of Object.entries(fragment.definitions ?? {})) {
    const current = Object.hasOwn(definitions, id) ? definitions[id] : undefined
    if (current) {
      const shared = Math.min(current.versions.length, item.versions.length)
      if (current.name !== item.name || JSON.stringify(current.versions.slice(0, shared)) !== JSON.stringify(item.versions.slice(0, shared))) {
        throw Error('「' + item.name + '」的定义版本与当前工作流冲突。请解除关联后再复制。')
      }
      if (shared === item.versions.length) continue
    }
    definitions[id] = item
  }
  return definitions
}
