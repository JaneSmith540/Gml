import assert from 'node:assert/strict'
import test from 'node:test'
import { canvasView, resolveWire } from './canvasView.ts'
import { groupPieces } from './groups.ts'
import { parameterChoices, publishedFields } from './groupInterface.ts'
import { connect, disconnect, links } from './workflow.ts'

const table = { kind: 'Data', format: 'Table' }
const input = (key, multiple = false) => ({
  label: key, params: {}, inputLabels: key ? { [key]: '数据表' } : {},
  multipleInputs: multiple ? { [key]: 2 } : {},
  outputLabels: { output: '输出表' },
  contract: { inputs: key ? { [key]: [table] } : {}, outputs: { output: table } },
})
const catalog = { source: input(''), step: input('data'), join: input('tables', true) }
const original = {
  schemaVersion: 1, nodes: {
    source: { type: 'source' },
    before: { type: 'step', inputs: { data: 'source' } },
    middle: { type: 'step', inputs: { data: 'before' } },
    merge: { type: 'join', inputs: { tables: ['source', 'middle', 'source'] } },
    last: { type: 'step', inputs: { data: 'merge' } },
  },
}

test('封装只折叠内部连线，重复输入的每条线仍能独立断开和重新连接', () => {
  const { graph, id } = groupPieces(original, ['middle', 'merge'])
  const view = canvasView(graph, catalog, links(graph, catalog))
  const group = view.cards.get(id)
  assert.equal(group.inputs.length, 4)
  assert.equal(group.outputs.length, 1)
  assert.equal(view.wires.length, 5)
  const actual = view.wires.filter(item => item.target === id).map(wire =>
    resolveWire(view, wire.source, wire.sourceHandle, id, wire.targetHandle))
  assert.deepEqual(actual.map(link => link.index), [undefined, 0, 2])
  const next = disconnect(graph, actual[2])
  assert.deepEqual(next.nodes.merge.inputs.tables, ['source', 'middle'])
  const updated = canvasView(next, catalog, links(next, catalog))
  const socket = updated.cards.get(id).inputs.find(p => p.owner === 'merge' && p.index === 2)
  assert.deepEqual(connect(next, catalog, resolveWire(updated, 'source', 'output', id, socket.id)), graph)
})

test('从组合外部拖线，定位到嵌套内部的空入口和原始出口', () => {
  const inner = groupPieces(original, ['before', 'middle'])
  const { graph, id } = groupPieces(inner.graph, [inner.id, 'merge'])
  const start = disconnect(graph, { source: 'source', output: 'output', target: 'before', input: 'data' })
  const view = canvasView(start, catalog, links(start, catalog))
  const card = view.cards.get(id)
  const target = card.inputs.find(p => p.owner === 'before')
  const connected = connect(start, catalog, resolveWire(view, 'source', 'output', id, target.id))
  assert.equal(connected.nodes.before.inputs.data, 'source')
  assert.equal(resolveWire(view, id, card.outputs[0].id, 'last', 'data').source, 'merge')
  assert.equal(resolveWire(view, id, card.outputs[0].id, id, target.id), undefined)
})

test('同一出口可以供内外两个分支读取，子画布边界标记不参与选择或新增连线', () => {
  const { graph, id } = groupPieces(original, ['source', 'before'])
  const edges = links(graph, catalog)
  const outer = canvasView(graph, catalog, edges)
  assert.equal(outer.cards.get(id).outputs.filter(port => port.owner === 'source').length, 1)
  const inner = canvasView(graph, catalog, edges, id)
  assert.deepEqual(inner.ids, ['source', 'before'])
  assert.equal(inner.cards.size, 3)
  const crossing = inner.wires.find(w => w.link.target === 'merge')
  assert.ok(inner.cards.get(crossing.target).boundary)
  assert.equal(resolveWire(inner, crossing.source, crossing.sourceHandle, crossing.target, crossing.targetHandle), undefined)
})

test('端口改名不改接线。已接线的端口保持公开，内部使用的出口可另行公开', () => {
  const { graph, id } = groupPieces(original, ['before', 'middle'])
  graph.groups[id].interface = {
    inputs: { 'before.data': '训练集' },
    outputs: { 'before.output': '中间表', 'middle.output': null },
  }
  const edges = links(graph, catalog)
  const view = canvasView(graph, catalog, edges)
  const card = view.cards.get(id)
  assert.equal(card.inputs[0].label, '训练集')
  assert.equal(card.outputs[0].label, '中间表')
  assert.equal(card.outputs[1].owner, 'middle')
  assert.equal(card.choices.outputs[1].connected, true)
  assert.equal(card.choices.outputs[0].auto, false)
  assert.equal(view.wires.find(w => w.source === id).sourceHandle, 'middle.output')
  assert.deepEqual(resolveWire(view, id, 'before.output', 'last', 'data'), {
    source: 'before', output: 'output', target: 'last', input: 'data', index: undefined,
  })
  const next = disconnect(graph, edges.find(link => link.source === 'middle'))
  const updated = canvasView(next, catalog, links(next, catalog))
  assert.equal(updated.cards.get(id).outputs.length, 1)
  assert.equal(resolveWire(updated, id, 'middle.output', 'last', 'data'), undefined)
})

test('空闲入口可以隐藏，多输入按位置命名并保持序号', () => {
  const { graph, id } = groupPieces(original, ['middle', 'merge'])
  graph.groups[id].interface = {
    inputs: { 'middle.data': null, 'merge.tables:2': '样本表', 'merge.tables:3': null },
  }
  const edited = disconnect(graph, links(graph, catalog).find(link => link.target === 'middle'))
  const view = canvasView(edited, catalog, links(edited, catalog))
  const card = view.cards.get(id)
  assert.deepEqual(card.inputs.map(input => input.id), ['merge.tables:0', 'merge.tables:2'])
  assert.equal(card.inputs[1].label, '样本表')
  assert.equal(resolveWire(view, 'source', 'output', id, 'merge.tables:2').index, 2)
  assert.equal(resolveWire(view, 'source', 'output', id, 'middle.data'), undefined)
})

test('外层只列出内层已公开的出口和参数，可以再改名，不能绕过隐藏设置', () => {
  const inner = groupPieces(original, ['before', 'middle'])
  inner.graph.groups[inner.id].interface = { params: { 'middle.count': '行数' } }
  const { graph, id } = groupPieces(inner.graph, [inner.id, 'merge'])
  graph.groups[id].interface = {
    outputs: { 'before.output': '中间表' },
    params: { 'middle.count': '抽样行数', 'before.count': '不应显示' },
  }
  const edges = links(graph, catalog)
  const card = () => canvasView(graph, catalog, edges).cards.get(id)
  assert.deepEqual(card().outputs.map(item => item.owner), ['merge'])
  graph.groups[inner.id].interface.outputs = { 'before.output': '原始表格' }
  assert.equal(card().outputs.find(item => item.owner === 'before').label, '中间表')
  const eligible = () => parameterChoices(graph, catalog, id, () => ({ count: { label: '保留行数' } }))
  const visible = () => publishedFields(eligible(), graph.groups[id].interface)
  assert.deepEqual([...visible()], [['middle', { count: '抽样行数' }]])
  assert.equal(eligible().find(item => item.owner === 'middle').label, '行数')
  delete graph.groups[inner.id].interface.params
  assert.equal(visible().size, 0)
})

test('跳过空位不能把命名的多输入连到已隐藏的另一个入口', () => {
  const graph = {
    schemaVersion: 1, nodes: { source: { type: 'source' }, merge: { type: 'join' } },
    groups: { group: { name: '合并', x: 0, y: 0, members: ['merge'],
      interface: { inputs: { 'merge.tables:0': null, 'merge.tables:1': '额外列' } } } },
  }
  const view = canvasView(graph, catalog, [])
  const into = view.cards.get('group').inputs
  assert.deepEqual(into.map(item => item.label), ['额外列'])
  const link = resolveWire(view, 'source', 'output', 'group', into[0].id)
  assert.throws(() => connect(graph, catalog, link), /先连接第 1 个输入/)
  assert.equal(graph.nodes.merge.inputs, undefined)
})
