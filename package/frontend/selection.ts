import { position, cardWidth, cardHeight, columnStep, pieceHeight } from './starter.ts'
import { connect, removeBlocks, uniqueConnection, type Block, type Catalog, type Point, type Workflow } from './workflow.ts'

// 数字 ID 会改变对象枚举顺序。删减或加入拼图前先固定画布上的默认位置。
function positions(graph: Workflow): Record<string, Point> {
  return Object.fromEntries(Object.keys(graph.nodes).map((id, index) => [id, position(graph, id, index)]))
}

export function copyPieces(graph: Workflow, ids: string[]): Workflow {
  const selected = new Set(ids)
  const outside = Object.keys(graph.nodes).filter(id => !selected.has(id))
  const fragment = removeBlocks({ ...graph, layout: positions(graph) }, outside)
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

// 普通卡片留出拖动间距。合并列还需要容纳「添加输入」和额外的端口行。
function height(block: Block) {
  if (block.type !== 'table.Merge@1') return cardHeight + 26
  const connected = block.inputs?.tables?.length ?? 0
  const count = Math.max(2, connected, Math.min(connected + 256, block.inputCount ?? 0))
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

function offsetFor(group: Box[], existing: Box[], point?: Point) {
  const bounds = (axis: keyof Point) => {
    const values = group.map(box => box[axis])
    const first = Math.min(...values)
    const min = -1_000_000 - first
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

function boxes(points: Record<string, Point>, blocks: Workflow['nodes']) {
  return Object.entries(points).map(([id, at]) => ({ ...at, height: height(blocks[id]) }))
}

export function addPiece(graph: Workflow, catalog: Catalog, type: string, center: Point, source?: string, at?: Point) {
  const taken = new Set(Object.keys(graph.nodes))
  if (taken.size >= 256) throw Error('工作流最多包含 256 块拼图。')
  const stem = type.split('.')[1].split('@')[0].toLowerCase()
  let id = stem
  for (let n = 2; taken.has(id); n++) id = stem + n
  const ports = !at && source ? uniqueConnection(catalog[graph.nodes[source].type], catalog[type]) : undefined
  const point = at ?? center
  let origin = { x: point.x - cardWidth / 2, y: point.y - cardHeight / 2 }
  if (!at) {
    const points = positions(graph)
    if (ports && source) origin = { x: points[source].x + columnStep, y: points[source].y }
    origin = offsetFor([{ x: 0, y: 0, height: height({ type }) }], boxes(points, graph.nodes), origin)
  }
  const next = { ...graph, nodes: { ...graph.nodes, [id]: { type } }, layout: { ...graph.layout, [id]: origin } }
  return { id, graph: ports && source ? connect(next, catalog, { source, target: id, ...ports }) : next }
}

export function pastePieces(graph: Workflow, fragment: Workflow, point?: Point) {
  const ids = Object.keys(fragment.nodes)
  if (!ids.length) return { graph, ids: [] }
  const taken = new Set(Object.keys(graph.nodes))
  if (taken.size + ids.length > 256) throw Error('工作流最多包含 256 块拼图，请减少要粘贴的数量。')

  // 预留不冲突的原 ID，再一次性重写组内引用。被引用的拼图可能排在下游之后。
  for (const id of ids) taken.add(id)
  const mapping = new Map<string, string>()
  for (const id of ids) {
    const key = Object.hasOwn(graph.nodes, id) ? nextId(id, taken) : id
    mapping.set(id, key)
    taken.add(key)
  }
  function remap(ref: string) {
    const id = ref.split('.')[0]
    return mapping.get(id)! + ref.slice(id.length)
  }

  const nodes = { ...graph.nodes }
  const layout = positions(graph)
  const from = positions(fragment)
  const offset = offsetFor(boxes(from, fragment.nodes), boxes(layout, nodes), point)
  for (const [id, key] of mapping) {
    const block = structuredClone(fragment.nodes[id])
    if (block.inputs) {
      for (const [port, ref] of Object.entries(block.inputs)) {
        block.inputs[port] = Array.isArray(ref) ? ref.map(remap) : remap(ref)
      }
    }
    nodes[key] = block
    layout[key] = { x: from[id].x + offset.x, y: from[id].y + offset.y }
  }
  return { graph: { ...graph, nodes, layout }, ids: [...mapping.values()] }
}
