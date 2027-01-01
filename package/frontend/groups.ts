import { boxes, offsetFor, positions, type Measure } from './placement.ts'
import type { Group, Point, Workflow } from './workflow.ts'

export function parents(graph: Workflow) {
  const parent = new Map<string, string>()
  for (const [id, group] of Object.entries(graph.groups ?? {})) {
    for (const child of group.members) parent.set(child, id)
  }
  return parent
}

export function children(graph: Workflow, scope?: string): string[] {
  if (scope) {
    if (!Object.hasOwn(graph.groups ?? {}, scope)) throw Error('找不到组合拼图「' + scope + '」。')
    return [...graph.groups![scope].members]
  }
  const parent = parents(graph)
  return [...Object.keys(graph.nodes), ...Object.keys(graph.groups ?? {})].filter(id => !parent.has(id))
}

// 保留组合自身，便于移动和复制。只有真正的拼图可以作为计算依赖。
export function descendants(graph: Workflow, ids: string[]) {
  const result = new Set(ids)
  for (const id of result) {
    if (Object.hasOwn(graph.groups ?? {}, id)) {
      for (const child of graph.groups![id].members) result.add(child)
    }
  }
  return result
}

export function leafIds(graph: Workflow, ids: string[]) {
  return [...descendants(graph, ids)].filter(id => Object.hasOwn(graph.nodes, id))
}

// 在当前层，内部拼图的连线归属于它所在的组合。上层画布的拼图不参与选区判断。
export function layerOwners(graph: Workflow, ids: string[]) {
  const owners = new Map<string, string>()
  for (const id of ids) {
    for (const key of leafIds(graph, [id])) owners.set(key, id)
  }
  return owners
}

function withGroups(graph: Workflow, groups: Record<string, Group>) {
  const next: Workflow = { ...graph, groups }
  if (!Object.keys(groups).length) delete next.groups
  return next
}

// 接口指向普通拼图。在复制、删除和嵌套封装时同步更新引用，保留字段名和多输入序号。
export function mapInterface(group: Group, remap: (ref: string, label: string | null) => string | undefined): Group {
  const next = { ...group }
  if (group.modelOutput) {
    const ref = remap(group.modelOutput, '自定义模型出口')
    if (ref) next.modelOutput = ref
    else delete next.modelOutput
  }
  if (!group.interface) return next
  const sections = Object.entries(group.interface).flatMap(([kind, fields]) => {
    const entries = Object.entries(fields)
    const mapped = entries.flatMap(([ref, label]) => {
      const key = remap(ref, label)
      return key ? [[key, label]] : []
    })
    return mapped.length || !entries.length ? [[kind, Object.fromEntries(mapped)]] : []
  })
  if (sections.length || !Object.keys(group.interface).length) next.interface = Object.fromEntries(sections)
  else delete next.interface
  return next
}

export function forgetBindings(group: Group, removed: Set<string>) {
  if (!group.call) return group
  const bindings = Object.entries(group.call.bindings).filter(([, value]) => !removed.has(value))
  return { ...group, call: { ...group.call, bindings: Object.fromEntries(bindings) } }
}

// 清空内容时保留组合。只有明确删除组合本身时才移除它及其所有成员。
export function removeMembers(graph: Workflow, removed: Set<string>): Workflow {
  if (!graph.groups) return graph
  const groups: Record<string, Group> = {}
  for (const [id, group] of Object.entries(graph.groups)) {
    if (removed.has(id)) continue
    const members = group.members.filter(key => !removed.has(key))
    groups[id] = mapInterface({ ...forgetBindings(group, removed), members }, ref => removed.has(ref.split('.')[0]) ? undefined : ref)
  }
  return withGroups(graph, groups)
}

export class GroupSelectionError extends Error {
  missing: string[]

  constructor(message: string, missing: string[] = []) {
    super(message)
    this.missing = missing
  }
}

function checkSelection(graph: Workflow, layer: string[], selected: Set<string>, scope?: string, measure?: Measure) {
  const owners = layerOwners(graph, layer)
  const up = new Map(layer.map(id => [id, new Set<string>()]))
  const down = new Map(layer.map(id => [id, new Set<string>()]))
  for (const [key, target] of owners) {
    for (const ref of Object.values(graph.nodes[key].inputs ?? {}).flat()) {
      const source = owners.get(ref.split('.')[0])
      if (!source || source === target) continue
      up.get(target)!.add(source)
      down.get(source)!.add(target)
    }
  }

  // 从选区出发又回到选区的路径必须一并封装，否则外层会出现来回绕行的连线。
  function reachable(edges: Map<string, Set<string>>) {
    const seen = new Set(selected)
    for (const key of seen) {
      for (const next of edges.get(key)!) seen.add(next)
    }
    return seen
  }
  const upstream = reachable(up), downstream = reachable(down)
  const missing = layer.filter(id => !selected.has(id) && upstream.has(id) && downstream.has(id))
  const whole = new Set([...selected, ...missing])

  // 允许分支和汇合。只共享组外的输入或输出，不能算选区内部相连。
  const connected = new Set([whole.values().next().value!])
  for (const key of connected) {
    for (const next of [...up.get(key)!, ...down.get(key)!]) {
      if (whole.has(next)) connected.add(next)
    }
  }
  if (connected.size !== whole.size) {
    throw new GroupSelectionError('选中的拼图没有连在一起。请先连线，或重新选择相连的拼图。')
  }
  if (missing.length) {
    const cards = measure?.(graph, scope)
    const names = missing.slice(0, 2).map(id => '「' + (cards?.get(id)?.name ?? id) + '」').join('、')
    const more = missing.length > 2 ? '等 ' + missing.length + ' 块拼图' : ''
    throw new GroupSelectionError('中间还差' + names + more + '。请一起选中后再封装。', missing)
  }
}

export function groupPieces(graph: Workflow, ids: string[], measure?: Measure) {
  const selected = new Set(ids)
  if (selected.size < 2) throw Error('请至少选中两块拼图再封装。')
  const scope = parents(graph).get(ids[0])
  const layer = children(graph, scope)
  const members = layer.filter(key => selected.has(key))
  if (members.length !== selected.size) throw Error('只能封装同一层画布上的拼图。')
  checkSelection(graph, layer, selected, scope, measure)
  const points = boxes(graph, members)
  function middle(axis: keyof Point) {
    const values = points.map(box => box[axis])
    return (Math.min(...values) + Math.max(...values)) / 2
  }
  return addGroup(graph, { x: middle('x'), y: middle('y') }, scope, measure, members)
}

export function addGroup(graph: Workflow, point: Point, scope?: string, measure?: Measure, members: string[] = []) {
  const layer = children(graph, scope)
  const groups = { ...graph.groups }
  if (Object.keys(groups).length >= 256) throw Error('工作流最多包含 256 个组合拼图。')
  let id = 'group'
  for (let i = 2; Object.hasOwn(graph.nodes, id) || Object.hasOwn(groups, id); i++) id = 'group' + i

  const selected = new Set(members)
  const remaining = layer.filter(key => !selected.has(key))
  groups[id] = { x: 0, y: 0, name: '组合拼图', members }
  if (scope) {
    // 再次封装时将上层已公开的接口传到新层，隐藏设置仍只作用在原层。
    const { interface: published, modelOutput } = groups[scope]
    if ((published || modelOutput) && members.length) {
      const inside = descendants(graph, members)
      const outputs = { ...published?.outputs }
      // 把内部训练和预测一起封装时，对上层已指定的出口继续公开，不重复登记模型。
      if (modelOutput) outputs[modelOutput] ??= '训练好的模型'
      const settings = modelOutput ? { ...published, outputs } : published
      groups[id] = mapInterface({ ...groups[id], interface: settings }, (ref, label) =>
        label !== null && inside.has(ref.split('.')[0]) ? ref : undefined)
    }
    const keys = [...remaining]
    keys.splice(members.length ? layer.indexOf(members[0]) : keys.length, 0, id)
    groups[scope] = { ...groups[scope], members: keys }
  }
  const next = { ...graph, groups }
  const cards = measure?.(next, scope)
  const at = offsetFor(boxes(next, [id], cards), boxes(next, remaining, cards), point)
  groups[id] = { ...groups[id], ...at }
  return { graph: next, id }
}

// 组合与成员共享同一套画布坐标。拖动组合时同步平移内容，解封后仍在当前位置。
export function movePieces(graph: Workflow, points: Record<string, Point>): Workflow {
  const from = { ...positions(graph), ...graph.groups }
  const groups = { ...graph.groups }
  const layout = { ...graph.layout }
  for (const [id, point] of Object.entries(points)) {
    if (!Object.hasOwn(from, id)) continue
    const dx = point.x - from[id].x, dy = point.y - from[id].y
    for (const key of descendants(graph, [id])) {
      const at = { x: from[key].x + dx, y: from[key].y + dy }
      if (Object.hasOwn(groups, key)) groups[key] = { ...groups[key], ...at }
      else layout[key] = at
    }
  }
  return withGroups({ ...graph, layout }, groups)
}

export function ungroup(graph: Workflow, id: string, measure?: Measure): Workflow {
  const members = children(graph, id)
  const scope = parents(graph).get(id)
  const layer = children(graph, scope)
  const groups = { ...graph.groups }
  delete groups[id]
  const removed = new Set([id])
  for (const key of Object.keys(groups)) groups[key] = forgetBindings(groups[key], removed)
  if (scope) {
    groups[scope] = { ...groups[scope], members: layer.flatMap(key => key === id ? members : [key]) }
  }
  const next = withGroups(graph, groups)
  if (!members.length) return next
  // 封装后原位置可能新增了拼图。整体避让，保留组内布局。
  const cards = measure?.(next, scope)
  const blocks = boxes(next, members, cards)
  const siblings = boxes(next, layer.filter(key => key !== id), cards)
  const delta = offsetFor(blocks, siblings, undefined, boxes(graph, [...descendants(graph, members)]))
  if (!delta.x && !delta.y) return next
  return movePieces(next, Object.fromEntries(members.map((key, index) =>
    [key, { x: blocks[index].x + delta.x, y: blocks[index].y + delta.y }])))
}
