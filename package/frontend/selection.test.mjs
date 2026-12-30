import assert from 'node:assert/strict'
import test from 'node:test'
import { copyPieces, pastePieces } from './selection.ts'
import { starter } from './starter.ts'

const file = { type: 'dataset.File@1' }
const graph = (nodes, layout) => ({ schemaVersion: 1, nodes, layout })

test('选区只保留组内连线、配置与原位置，粘贴后可独立修改', () => {
  const original = starter('sklearn')
  original.nodes.split.name = '训练与验证'
  const fragment = copyPieces(original, ['prep', 'split', 'split'])
  assert.deepEqual(Object.keys(fragment.nodes), ['split', 'prep'])
  assert.deepEqual(fragment.nodes.split.inputs, {})
  assert.equal(fragment.nodes.split.name, '训练与验证')
  assert.deepEqual(fragment.layout.split, original.layout.split)
  const result = pastePieces(original, fragment, { x: 100, y: 500 })
  assert.deepEqual(result.ids, ['split2', 'prep2'])
  assert.deepEqual(result.graph.nodes.prep2.inputs, { data: 'split2.first', other: 'split2.second' })
  assert.deepEqual(result.graph.layout.split2, { x: 100, y: 500 })
  assert.deepEqual(result.graph.layout.prep2, { x: 330, y: 500 })
  result.graph.nodes.split2.params.target = '价格'
  assert.equal(fragment.nodes.split.params.target, 'target')
  fragment.nodes.split.params.target = '销量'
  assert.equal(original.nodes.split.params.target, 'target')
})

test('多表顺序、重复引用和命名出口独立于选择与声明顺序', () => {
  const original = graph({
    merge: { type: 'table.Merge@1', inputCount: 6, inputs: { tables: ['b', 'a.predictions', 'c', 'b'] } },
    a: { type: 'table.Fit@1' }, b: file, c: file,
  })
  const fragment = copyPieces(original, ['a', 'merge', 'b'])
  const { graph: result } = pastePieces(original, fragment)
  assert.deepEqual(result.nodes.merge2.inputs.tables, ['b2', 'a2.predictions', 'b2'])
  assert.equal(result.nodes.merge2.inputCount, 6)
  assert.deepEqual(original.nodes.merge.inputs.tables, ['b', 'a.predictions', 'c', 'b'])
})

test('重复粘贴保留可用 ID，按 Unicode 字符数限制后缀', () => {
  const key = '𠮷'.repeat(64)
  const fragment = graph({ 原表: file, 原表2: file, [key]: file })
  const first = pastePieces(graph({ 原表: file, [key]: file }), fragment)
  assert.deepEqual(first.ids, ['原表3', '原表2', '𠮷'.repeat(63) + '2'])
  const second = pastePieces(first.graph, fragment)
  assert.deepEqual(second.ids, ['原表4', '原表5', '𠮷'.repeat(63) + '3'])
  assert.equal(Object.keys(second.graph.nodes).length, 8)
})

test('无显式布局时按原索引复制，加入数字 ID 不移动原有拼图', () => {
  const fragment = copyPieces(graph({ a: file, b: file, c: file }), ['c'])
  assert.deepEqual(fragment.layout.c, { x: 460, y: 0 })
  const original = graph({ toString: file, b: file }, {})
  const { graph: result } = pastePieces(original, graph({ 1: file }))
  assert.deepEqual(result.layout.toString, { x: 0, y: 0 })
  assert.deepEqual(result.layout.b, { x: 230, y: 0 })
  assert.ok(result.layout[1].y >= 76)
})

test('重复粘贴避开多输入卡片和先前的副本，保持组内间距', () => {
  const original = graph({ merge: { type: 'table.Merge@1', inputCount: 10 } })
  const fragment = graph({ source: file, head: { type: 'table.FirstRows@1', inputs: { data: 'source' } } })
  const first = pastePieces(original, fragment)
  assert.ok(first.graph.layout.source.y >= 284)
  const second = pastePieces(first.graph, fragment)
  assert.ok(second.graph.layout.source2.y >= first.graph.layout.source.y + 76)
  assert.equal(second.graph.layout.source2.y, second.graph.layout.head2.y)
})

test('到达下边界时向上避让，纵向无空间时横向避让', () => {
  const end = { x: 0, y: 1_000_000 }
  const single = graph({ a: file }, { a: end })
  const result = pastePieces(single, single)
  assert.ok(result.graph.layout.a2.y <= end.y - 76)
  const tall = graph({ a: file, b: file }, { a: end, b: { x: 0, y: -1_000_000 } })
  const { layout } = pastePieces(tall, tall).graph
  assert.ok(layout.a2.x > 148)
  assert.equal(layout.b2.x, layout.a2.x)
  assert.equal(layout.b2.y, -1_000_000)
})

test('空选区保持原图，超出数量限制时不会部分粘贴', () => {
  const full = graph(Object.fromEntries(Array.from({ length: 256 }, (_, i) => [i, file])))
  assert.deepEqual(pastePieces(full, copyPieces(full, [])), { graph: full, ids: [] })
  assert.throws(() => pastePieces(full, starter('local')), /256/)
  assert.equal(Object.keys(full.nodes).length, 256)
})
