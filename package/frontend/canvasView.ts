import { children, layerOwners, parents } from './groups.ts'
import { isPublic, outputConnections, portChoice, type Choice } from './groupInterface.ts'
import { canConnect } from './ports.ts'
import { caption, columnStep, position, slots, title } from './starter.ts'
import { connect, disconnect, type Catalog, type Link, type Point, type Workflow } from './workflow.ts'

// 组合拼图只代理显示。每个圆扣都能定位到原拼图、端口和多输入序号。
export type Socket = {
  id: string
  label: string
  owner: string
  port: string
  index?: number
  model?: boolean
  // 成对接线时，同一拼图上与本端口配合的另一个真实端口。
  companion?: string
}

export type Card = {
  id: string
  type: string
  name: string
  summary: string
  version?: number
  mirror?: string
  point: Point
  inputs: Socket[]
  outputs: Socket[]
  choices?: { inputs: Choice[]; outputs: Choice[] }
  boundary?: boolean
}

// 一条画布连线可以同时传递两张切片。工作流仍分别保存两张表的引用。
export type CanvasLink = Link & { paired?: Link }

export type Wire = {
  source: string
  target: string
  sourceHandle: string
  targetHandle: string
  link: CanvasLink
}

// 只有明确声明用途的端口才会成对接线，避免按名称猜测自定义拼图的含义。
const pairedOutputs = new Map([
  ['table.Split@1', { id: 'slices', label: '两张数据切片', port: 'first', companion: 'second' }],
])
const pairedInputs = new Map([
  ['table.Prepare@1', { port: 'data', companion: 'other' }],
  ['table.Fit@1', { port: 'data', companion: 'other' }],
])

function projectPairs(graph: Workflow, cards: Map<string, Card>, wires: Wire[]) {
  const candidates = new Map<string, Socket>()
  const companions = new Map<string, Link>()
  for (const card of cards.values()) {
    const output = pairedOutputs.get(card.type)
    if (output && card.outputs.length === 2 &&
      [output.port, output.companion].every(p => card.outputs.some(s => s.port === p))) {
      candidates.set(card.id, { ...output, owner: card.id })
    }
    const input = pairedInputs.get(card.type)
    if (!input) continue
    const primary = card.inputs.find(s => s.port === input.port)
    if (primary && card.inputs.some(s => s.port === input.companion)) primary.companion = input.companion
  }
  // 单独使用切片、交换顺序或跨层接线时，保留原来的独立端口。
  for (const { source, target, link } of wires) {
    const out = candidates.get(source)
    if (!out) continue
    const into = cards.get(target)?.inputs.find(s => s.companion)
    const inputs = graph.nodes[target]?.inputs
    if (!into?.companion || inputs?.[into.port] !== source + '.' + out.port ||
      inputs[into.companion] !== source + '.' + out.companion ||
      (link.input !== into.port && link.input !== into.companion)) {
      candidates.delete(source)
    } else if (link.input === into.companion) {
      companions.set(target, link)
    }
  }
  for (const [id, socket] of candidates) cards.get(id)!.outputs = [socket]
  return wires.flatMap(wire => {
    const out = candidates.get(wire.source)
    if (!out) return [wire]
    const paired = companions.get(wire.target)
    if (wire.link === paired) return []
    return [{ ...wire, sourceHandle: out.id, link: { ...wire.link, paired } }]
  })
}

const incoming = '$in', outgoing = '$out'
const slot = (port: string, index?: number) => index === undefined ? port : port + ':' + index
const handle = (card: string, owner: string, port: string) => card === owner ? port : owner + '.' + port

export function canvasView(graph: Workflow, catalog: Catalog, links: Link[], scope?: string) {
  const cards = new Map<string, Card>()
  const ids = children(graph, scope)
  const owners = layerOwners(graph, ids)
  const points = new Map(Object.keys(graph.nodes).map((id, i) => [id, position(graph, id, i)]))
  for (const id of ids) {
    const group = graph.groups && Object.hasOwn(graph.groups, id) ? graph.groups[id] : undefined
    const block = graph.nodes[id]
    const piece = block && catalog[block.type]
    cards.set(id, {
      id, type: group ? 'group' : block.type,
      name: group ? group.name : title(block, piece),
      point: group ? { x: group.x, y: group.y } : points.get(id)!,
      version: group?.call?.version,
      summary: group?.call ? '第 ' + group.call.version + ' 版 · ' + group.members.length + ' 块拼图'
        : group ? group.members.length + ' 块拼图 · 双击进入子画布' : caption(block, piece),
      inputs: [], outputs: [], choices: group ? { inputs: [], outputs: [] } : undefined,
    })
  }

  const parent = parents(graph)
  const outputs = outputConnections(links, parent)
  const internalInputs = new Set<string>(), externalInputs = new Set<string>()
  const wires: Wire[] = []
  for (const link of links) {
    const source = owners.get(link.source) ?? incoming
    const target = owners.get(link.target) ?? outgoing
    if (source === incoming && target === outgoing) continue
    const output = handle(source, link.source, link.output)
    const input = handle(target, link.target, slot(link.input, link.index))
    if (source === target) {
      internalInputs.add(input)
    } else {
      externalInputs.add(input)
      wires.push({ source, target, sourceHandle: output, targetHandle: input, link })
    }
  }

  function addPort(card: Card, direction: 'inputs' | 'outputs', socket: Socket) {
    if (card.choices) {
      const { owner, id, label } = socket
      const item = portChoice(graph, parent, card.id, direction, owner, id, label,
        direction === 'outputs' ? outputs.get(id) : undefined, direction === 'inputs' && externalInputs.has(id))
      if (!item) return
      card.choices[direction].push(item)
      const alias = graph.groups![card.id].interface?.[direction]?.[id]
      if (!isPublic(item, alias)) return
      socket.label = alias ?? item.label
    }
    card[direction].push(socket)
  }

  // 内部已经接线的入口不能再从外层接线。出口可以供多个分支使用。
  for (const [owner, id] of owners) {
    const block = graph.nodes[owner]
    const piece = catalog[block.type]
    const card = cards.get(id)!
    const prefix = owner === id ? '' : title(block, piece) + ' · '
    // 组合外没有「添加输入」按钮，多输入拼图要留一个可追加的空位。
    for (const input of slots(block, piece, owner !== id)) {
      const key = handle(id, owner, input.slot)
      if (owner !== id && internalInputs.has(key)) continue
      addPort(card, 'inputs', { id: key, label: prefix + input.label, owner, port: input.key, index: input.index })
    }
    for (const [port, label] of Object.entries(piece.outputLabels)) {
      const key = handle(id, owner, port)
      addPort(card, 'outputs', { id: key, label: prefix + label, owner, port, model: piece.contract.outputs[port].kind === 'Model' })
    }
  }

  // 子画布两侧只显示跨层连接，边界标记不写入工作流，也不参与框选。
  if (scope) {
    const points = [...cards.values()].map(card => card.point)
    const xs = points.map(p => p.x), ys = points.map(p => p.y)
    for (const side of [incoming, outgoing]) {
      const left = side === incoming
      const ports = new Map<string, Socket>()
      for (const wire of wires) {
        if ((left ? wire.source : wire.target) !== side) continue
        const id = left ? wire.sourceHandle : wire.targetHandle
        const { source, target, output, input } = wire.link
        const owner = left ? source : target
        const block = graph.nodes[owner]
        const piece = catalog[block.type]
        const label = left ? piece.outputLabels[output] : piece.inputLabels[input]
        ports.set(id, { id, label: title(block, piece) + ' · ' + label, owner, port: left ? output : input })
      }
      if (!ports.size) continue
      cards.set(side, {
        id: side, type: 'boundary', boundary: true, name: left ? '上层输入' : '上层输出',
        summary: [...ports.values()].map(p => p.label).join('、'),
        point: { x: left ? Math.min(...xs) - columnStep : Math.max(...xs) + columnStep,
          y: (Math.min(...ys) + Math.max(...ys)) / 2 },
        inputs: left ? [] : [...ports.values()], outputs: left ? [...ports.values()] : [],
      })
    }
  }
  // 详情面板按真实端口逐项编辑。画布只展示投影后的端口和连线。
  const rawOutputs = new Map([...cards].map(([id, card]) => [id, card.outputs]))
  const contract = (owner: string) => catalog[graph.nodes[owner].type].contract
  // 拖线只允许接入空位。用真实拼图的输入判断占用，包含组合内部和折叠显示的第二张切片。
  function canAdd({ source, output, target, input, index }: Link) {
    const value = graph.nodes[target].inputs?.[input]
    if (Array.isArray(value) ? index === undefined || index < value.length : value !== undefined) return false
    return canConnect(contract(source), output, contract(target), input)
  }
  return { cards, wires: projectPairs(graph, cards, wires), connections: wires, rawOutputs, canAdd, ids }
}

export type CanvasView = ReturnType<typeof canvasView>

export function resolveWire(view: CanvasView, from: string, output: string, to: string, input: string): CanvasLink | undefined {
  const source = view.cards.get(from), target = view.cards.get(to)
  if (!source || !target || source.boundary || target.boundary || from === to) return
  const out = source.outputs.find(port => port.id === output)
  const into = target.inputs.find(port => port.id === input)
  if (!out || !into) return
  const link: CanvasLink = { source: out.owner, target: into.owner, output: out.port, input: into.port, index: into.index }
  if (!view.canAdd(link)) return
  if (out.companion) {
    if (!into.companion) return
    link.paired = { source: out.owner, output: out.companion, target: into.owner, input: into.companion }
    if (!view.canAdd(link.paired)) return
  }
  return link
}

export function editWire(graph: Workflow, catalog: Catalog, link: CanvasLink, remove = false) {
  const edit = (draft: Workflow, edge: Link) => remove ? disconnect(draft, edge) : connect(draft, catalog, edge)
  const next = edit(graph, link)
  return link.paired ? edit(next, link.paired) : next
}
