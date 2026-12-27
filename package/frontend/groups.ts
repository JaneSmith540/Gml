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

function withGroups(graph: Workflow, groups: Record<string, Group>) {
  const next: Workflow = { ...graph, groups }
  if (!Object.keys(groups).length) delete next.groups
  return next
}

// 仅保留仍含普通拼图的组合。移除最后一个成员时，一并清理空的上层组合。
export function pruneGroups(graph: Workflow): Workflow {
  if (!graph.groups) return graph
  const parent = parents(graph)
  const kept = new Set(Object.keys(graph.nodes))
  for (const id of kept) {
    const scope = parent.get(id)
    if (scope) kept.add(scope)
  }
  const groups: Record<string, Group> = {}
  for (const [id, group] of Object.entries(graph.groups)) {
    if (kept.has(id)) groups[id] = { ...group, members: group.members.filter(key => kept.has(key)) }
  }
  return withGroups(graph, groups)
}

export function groupPieces(graph: Workflow, ids: string[], measure?: Measure) {
  const selected = new Set(ids)
  if (selected.size < 2) throw Error('请至少选中两块拼图再封装。')
  const scope = parents(graph).get(ids[0])
  const layer = children(graph, scope)
  const members = layer.filter(key => selected.has(key))
  if (members.length !== selected.size) throw Error('只能封装同一层画布上的拼图。')
  const groups = { ...graph.groups }
  if (Object.keys(groups).length >= 256) throw Error('工作流最多包含 256 个组合拼图。')
  let id = 'group'
  for (let i = 2; Object.hasOwn(graph.nodes, id) || Object.hasOwn(groups, id); i++) id = 'group' + i

  const points = boxes(graph, members)
  function middle(axis: keyof Point) {
    const values = points.map(box => box[axis])
    return (Math.min(...values) + Math.max(...values)) / 2
  }
  const remaining = layer.filter(key => !selected.has(key))
  groups[id] = { x: 0, y: 0, name: '组合拼图', members }
  if (scope) {
    const keys = [...remaining]
    keys.splice(layer.indexOf(members[0]), 0, id)
    groups[scope] = { ...groups[scope], members: keys }
  }
  const next = { ...graph, groups }
  const cards = measure?.(next, scope)
  const center = { x: middle('x'), y: middle('y') }
  const at = offsetFor(boxes(next, [id], cards), boxes(next, remaining, cards), center)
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
  if (scope) {
    groups[scope] = { ...groups[scope], members: layer.flatMap(key => key === id ? members : [key]) }
  }
  const next = withGroups(graph, groups)
  // 封装后原位置可能新增了拼图。整体避让，保留组内布局。
  const cards = measure?.(next, scope)
  const blocks = boxes(next, members, cards)
  const siblings = boxes(next, layer.filter(key => key !== id), cards)
  const delta = offsetFor(blocks, siblings, undefined, boxes(graph, [...descendants(graph, members)]))
  if (!delta.x && !delta.y) return next
  return movePieces(next, Object.fromEntries(members.map((key, index) =>
    [key, { x: blocks[index].x + delta.x, y: blocks[index].y + delta.y }])))
}
