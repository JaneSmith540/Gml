import type { CanvasView } from './canvasView.ts'
import { position, cardWidth, pieceHeight } from './starter.ts'
import type { Block, Point, Workflow } from './workflow.ts'

// 数字 ID 会改变对象枚举顺序。删减或加入拼图前先固定画布上的默认位置。
export function positions(graph: Workflow): Record<string, Point> {
  return Object.fromEntries(Object.keys(graph.nodes).map((id, index) => [id, position(graph, id, index)]))
}

// 普通卡片留出拖动间距。合并列还需要容纳「添加输入」和额外的端口行。
export function height(block?: Block, ports = 0) {
  if (block?.type !== 'table.Merge@1') return pieceHeight(ports) + 26
  const connected = block.inputs?.tables?.length ?? 0
  const count = Math.max(2, ports, connected, Math.min(connected + 256, block.inputCount ?? 0))
  return pieceHeight(count) + 58
}

type Box = Point & { height: number }
type Interval = [number, number]

// 每对卡片只产生一段不能使用的偏移量。优先向下或向右找空位，触及边界时再反向找。
function freeOffset(initial: number, min: number, max: number, blocked: Interval[]) {
  let offset = initial
  for (const [lo, hi] of blocked.sort((a, b) => a[0] - b[0])) {
    if (lo < offset && offset < hi) offset = hi
  }
  if (offset <= max) return offset
  offset = initial
  for (const [lo, hi] of blocked.sort((a, b) => b[1] - a[1])) {
    if (lo < offset && offset < hi) offset = lo
  }
  if (offset >= min) return offset
}

export function offsetFor(group: Box[], existing: Box[], point?: Point, boundsPoints: Point[] = group) {
  const bounds = (axis: keyof Point) => {
    const values = boundsPoints.map(box => box[axis])
    const first = Math.min(...group.map(box => box[axis]))
    const min = -1_000_000 - Math.min(...values)
    const max = 1_000_000 - Math.max(...values)
    const initial = Math.max(min, Math.min(max, (point?.[axis] ?? first) - first))
    return { initial, min, max }
  }
  const x = bounds('x'), y = bounds('y')
  const clearance = cardWidth + 22
  const vertical: Interval[] = [], horizontal: Interval[] = []
  for (const box of group) {
    for (const other of existing) {
      const dx = other.x - box.x, dy = other.y - box.y
      if (Math.abs(dx - x.initial) < clearance) vertical.push([dy - box.height, dy + other.height])
      if (dy - box.height < y.initial && y.initial < dy + other.height) horizontal.push([dx - clearance, dx + clearance])
    }
  }
  const dy = freeOffset(y.initial, y.min, y.max, vertical)
  if (dy !== undefined) return { x: x.initial, y: dy }
  const dx = freeOffset(x.initial, x.min, x.max, horizontal)
  if (dx !== undefined) return { x: dx, y: y.initial }
  throw Error('画布边界附近空间不足，请移动拼图或缩小选区。')
}

// 端口数量取自当前层的实际卡片，组合内部的连线不占外部端口。
export type Measure = (graph: Workflow, scope?: string) => CanvasView['cards']

export function boxes(graph: Workflow, ids: string[], cards?: CanvasView['cards']): Box[] {
  const points = { ...positions(graph), ...graph.groups }
  return ids.map(id => {
    const { x, y } = points[id]
    const card = cards?.get(id)
    const block = Object.hasOwn(graph.nodes, id) ? graph.nodes[id] : undefined
    const ports = card ? Math.max(card.inputs.length, card.outputs.length)
      : block ? 0 : graph.groups![id].members.length
    return { x, y, height: height(block, ports) }
  })
}
