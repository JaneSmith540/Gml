import assert from 'node:assert/strict'
import test from 'node:test'
import { displayGraph, mirrorEntry, objectFamilies, objectLabel } from './objectRefs.ts'
import { copyPieces, pastePieces } from './selection.ts'
import { links, parseWorkflow } from './workflow.ts'

const model = { kind: 'Model', capabilities: ['predict'] }
const data = { kind: 'Data', format: 'Table' }
const catalog = {
  'object.Model@1': { contract: { inputs: {}, outputs: { output: model } } },
  'object.Data@1': { contract: { inputs: {}, outputs: { output: data } } },
  'table.Infer@1': { contract: { inputs: { data: [data], model: [model] }, outputs: { output: data } }, multipleInputs: {} },
}
const tree = { id: 'a'.repeat(32), family: 'f', kind: 'model', source: 'fit', output: 'fit.fitted',
  name: '分类器', algorithm: 'RandomForestClassifier', version: 1 }
const items = [
  tree, { ...tree, id: 'b'.repeat(32), version: 2, alias: '基准' },
  { id: 'c'.repeat(32), family: 't', kind: 'data', name: '验证集', source: 'split', output: 'split.second', version: 1 },
]
const graph = {
  schemaVersion: 1,
  nodes: {
    a: { type: 'object.Model@1', params: { object_id: tree.id } },
    b: { type: 'object.Data@1', params: { object_id: items[2].id } },
    next: { type: 'table.Infer@1', inputs: { model: 'a', data: 'b' } },
  },
}
const parse = draft => parseWorkflow(JSON.stringify(draft), catalog)

test('对象栏按来源分组并按版本倒序，支持搜索算法、别名和出口', () => {
  assert.deepEqual(objectFamilies(items, 'model', 'forest'), [[items[1], tree]])
  assert.deepEqual(objectFamilies(items, 'model', '基准'), [[items[1]]])
  assert.deepEqual(objectFamilies(items, 'data', 'split.second'), [[items[2]]])
  assert.equal(objectLabel(items[1]), '分类器 · v2 · 基准')
  assert.equal(displayGraph(graph, items).nodes.a.name, '分类器')
  assert.equal(displayGraph(graph, []).nodes.a.name, undefined)
  assert.equal(graph.nodes.a.name, undefined)
  assert.equal(mirrorEntry(graph.nodes.a, [items[1]]), undefined)
})

test('复制镜像保留对象引用，连接和校验沿用普通拼图的类型约束', () => {
  const original = parse(graph)
  const copy = parse(pastePieces(original, copyPieces(original, ['a', 'b', 'next'])).graph)
  assert.equal(copy.nodes.a2.params.object_id, tree.id)
  assert.deepEqual(copy.nodes.next2.inputs, { model: 'a2', data: 'b2' })
  assert.equal(links(copy, catalog).length, 4)
  copy.nodes.a2.params.object_id = items[1].id
  assert.equal(copy.nodes.a.params.object_id, tree.id)
  copy.nodes.next2.inputs.model = 'b2'
  assert.throws(() => parse(copy), /无法接到/)
  for (const params of [{}, { object_id: '../path' }, { object_id: 0 }, { object_id: tree.id, path: 'a' }]) {
    assert.throws(() => parse({ ...graph, nodes: { a: { type: 'object.Model@1', params } } }), /ID|未知字段/)
  }
})
