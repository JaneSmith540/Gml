import { canvasView } from './canvasView.ts'
import { allocateIds, callFragment, pieceIds, remapPieces } from './fragments.ts'
import { children, descendants, forgetBindings, mapInterface, parents } from './groups.ts'
import { positions } from './placement.ts'
import { copyPieces } from './selection.ts'
import { links, type Catalog, type Group, type Workflow } from './workflow.ts'

// 去掉外部连线时，保留多输入的空位。数组中间不能留空，不能让后面的内部连线换位置。
function keepPorts(graph: Workflow, fragment: Workflow, catalog: Catalog) {
  for (const id of Object.keys(fragment.nodes)) {
    for (const refs of Object.values(graph.nodes[id].inputs ?? {})) {
      if (!Array.isArray(refs)) continue
      const internal = refs.map(ref => Object.hasOwn(fragment.nodes, ref.split('.')[0]))
      if (!internal.includes(false)) continue
      if (internal.lastIndexOf(true) > internal.indexOf(false)) {
        throw Error('「' + id + '」有组外输入排在组内输入之前。请先把组内连线排在前面，再保存定义。')
      }
      const block = fragment.nodes[id]
      block.inputCount = Math.max(block.inputCount ?? 0, refs.length)
    }
  }

  // 同一出口同时供组内外使用时，移除外部连线后会自动隐藏。逐层保留它的公开名称。
  const edges = links(graph, catalog)
  const parent = parents(graph)
  const inside = (id: string) => Object.hasOwn(fragment.nodes, id)
  const internal = new Set(edges.filter(link => inside(link.target)).map(link => link.source + '.' + link.output))
  for (const { source, target, output, input, index } of edges) {
    if (inside(target) && !inside(source)) {
      const key = target + '.' + input + (index === undefined ? '' : ':' + index)
      for (let id = parent.get(target); id && Object.hasOwn(fragment.groups!, id); id = parent.get(id)) {
        const fields = fragment.groups![id].interface?.inputs
        if (fields?.[key] === null) delete fields[key]
      }
    }
    if (!inside(source) || inside(target)) continue
    const key = source + '.' + output
    const block = graph.nodes[source]
    const piece = catalog[block.type]
    let name = piece.outputLabels[output]
    for (let id = parent.get(source); id && Object.hasOwn(fragment.groups!, id); id = parent.get(id)) {
      const group = fragment.groups![id]
      const current = group.interface?.outputs?.[key]
      if (current) name = current
      else if (current === null || internal.has(key)) {
        group.interface = { ...group.interface, outputs: { ...group.interface?.outputs, [key]: name } }
      }
    }
  }
}

function newDefinitionId() {
  return 'def_' + crypto.getRandomValues(new Uint32Array(4)).join('_')
}

export function publish(graph: Workflow, id: string, catalog: Catalog): Workflow {
  const group = graph.groups![id]
  const { call } = group
  const definition = call?.definition ?? newDefinitionId()
  const item = graph.definitions?.[definition] ?? { name: group.name, versions: [] }
  if (!call && Object.values(graph.definitions ?? {}).some(entry => entry.name === item.name)) {
    throw Error('拼图库中已有「' + item.name + '」。请给这块组合换个名称再保存。')
  }
  const fragment = copyPieces(graph, [id])
  if (!Object.keys(fragment.nodes).length) throw Error('请先在子画布添加拼图，再保存定义。')
  delete fragment.groups![id].call
  fragment.groups![id].name = item.name
  keepPorts(graph, fragment, catalog)

  // 从任意调用发布时，还原定义内的 ID。旧版已删的成员仍占用原 ID，避免切换版本时接错线。
  const previous = new Map(Object.entries(call?.bindings ?? {}).map(([key, value]) => [value, key]))
  const mapping = allocateIds(fragment, new Set(item.versions.flatMap(pieceIds)), previous)
  const snapshot: Workflow = { schemaVersion: 1, ...remapPieces(fragment, mapping) }
  const versions = [...item.versions, snapshot]
  const bindings = Object.fromEntries([...mapping].map(([value, key]) => [key, value]))
  const saved = { ...group, call: { definition, version: versions.length, bindings } }
  return {
    ...graph, groups: { ...graph.groups, [id]: saved },
    definitions: { ...graph.definitions, [definition]: { ...item, versions } },
  }
}

export function detach(graph: Workflow, id: string): Workflow {
  const group = { ...graph.groups![id] }
  delete group.call
  return { ...graph, groups: { ...graph.groups, [id]: group } }
}

export function removeDefinition(graph: Workflow, id: string): Workflow {
  const used = (source: Workflow) => Object.values(source.groups ?? {}).some(group => group.call?.definition === id)
  if (used(graph)) throw Error('画布上还有调用，请先在组合详情中解除关联或删除对应拼图。')
  for (const item of Object.values(graph.definitions!)) {
    if (item.versions.some(used)) throw Error('「' + item.name + '」的定义仍引用这个组合，请先移除引用它的定义。')
  }
  const definitions = { ...graph.definitions }
  delete definitions[id]
  const next: Workflow = { ...graph, definitions }
  if (!Object.keys(definitions).length) delete next.definitions
  return next
}

// 切换时只替换本次调用。保留外部连线的原端口和序号，不能接回就中止本次操作。
function reconnect(graph: Workflow, id: string, inside: Set<string>, replacement: Workflow, catalog: Catalog) {
  const card = canvasView(replacement, catalog, links(replacement, catalog)).cards.get(id)!
  for (const link of links(graph, catalog)) {
    const { source, target, input, index, output } = link
    if (inside.has(source) === inside.has(target)) continue
    const incoming = inside.has(target)
    const key = incoming ? target : source
    const block = replacement.nodes[key]
    const compatible = incoming
      ? card.inputs.some(port => port.owner === target && port.port === input && port.index === index)
      : card.outputs.some(port => port.owner === source && port.port === output)
    const value = block?.inputs?.[input]
    if (!compatible || block?.type !== graph.nodes[key].type ||
        (incoming && index !== undefined && index !== (Array.isArray(value) ? value.length : 0))) {
      throw Error('所选版本无法保留「' + source + ' → ' + target + '」的接线。请先断开这条线，或从拼图库添加新调用。')
    }
    if (incoming) {
      const original = graph.nodes[target].inputs![input]
      const ref = index === undefined ? original : [...(Array.isArray(value) ? value : []), original[index]]
      block.inputs = { ...block.inputs, [input]: ref }
    }
  }
}

export function switchVersion(graph: Workflow, id: string, version: number, catalog: Catalog): Workflow {
  const group = graph.groups![id]
  const call = group.call!
  const fragment = callFragment(graph, call.definition, version)
  const [root] = children(fragment)
  const origin = fragment.groups![root]
  const bound = new Map(Object.entries(call.bindings).filter(([key, target]) =>
    target !== id && Object.hasOwn(fragment.nodes, key) === Object.hasOwn(graph.nodes, target)))
  bound.set(root, id)
  const mapping = allocateIds(fragment, new Set(pieceIds(graph)), bound)
  const parts = remapPieces(fragment, mapping, { x: group.x - origin.x, y: group.y - origin.y })
  parts.groups[id].name = group.name
  const inside = descendants(graph, [id])
  reconnect(graph, id, inside, { schemaVersion: 1, ...parts }, catalog)

  const nodes = { ...graph.nodes }, layout = positions(graph)
  const groups: Record<string, Group> = {}
  const removed = new Set(inside)
  for (const key of mapping.values()) removed.delete(key)
  for (const key of removed) {
    delete nodes[key]
    delete layout[key]
  }
  for (const [key, current] of Object.entries(graph.groups!)) {
    if (inside.has(key)) continue
    groups[key] = mapInterface(forgetBindings(current, removed), (ref, label) => {
      if (!removed.has(ref.split('.')[0])) return ref
      if (label === null) return
      throw Error('切换后「' + current.name + '」将失去公开项「' + label + '」。请先在上层组合中取消公开。')
    })
  }
  return {
    ...graph, groups: { ...groups, ...parts.groups },
    nodes: { ...nodes, ...parts.nodes }, layout: { ...layout, ...parts.layout },
  }
}
