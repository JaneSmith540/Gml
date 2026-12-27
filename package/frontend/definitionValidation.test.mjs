import assert from 'node:assert/strict'
import test from 'node:test'
import { parseWorkflow } from './workflow.ts'

const table = { kind: 'Data', format: 'Table' }
const piece = { type: 'table.FirstRows@1' }
const catalog = {
  [piece.type]: {
    contract: { inputs: { data: [table] }, outputs: { output: table } },
    multipleInputs: {}, params: { count: {} },
  },
}
const group = (...members) => ({ name: '取样', x: 0, y: 0, members })
const parse = graph => parseWorkflow(JSON.stringify(graph), catalog)
const draft = (groups, nodes = {}) => ({ schemaVersion: 1, nodes, groups })
const definition = (...versions) => ({ name: '预览', versions })
const snapshot = draft(
  { root: { ...group('head', 'sub'), interface: { params: { 'head.count': '行数' } } }, sub: group('tail') },
  { head: piece, tail: { ...piece, inputs: { data: 'head' } } },
)
const call = (definition, target, bindings = {}) => ({ definition, version: 1, bindings: { root: target, ...bindings } })
const invoke = (target, definition) => ({ ...group(), call: call(definition, target) })
const nested = id => draft({ root: group('child'), child: invoke('child', id) })

test('先登记所有版本再解析调用，允许定义与实例同名、引用后面的定义和局部增删成员', () => {
  const graph = {
    ...draft({
      outer: { ...group('a', 'b'), call: call('outer', 'outer', { child: 'a' }) },
      a: { ...group('copy', 'new'), call: call('inner', 'a', { head: 'copy' }) },
      b: { ...group(), call: { ...call('inner', 'b'), version: 2 } },
    }, { copy: piece, new: piece }),
    definitions: { outer: definition(nested('inner')), inner: definition(snapshot, draft({ root: group() })) },
  }
  assert.deepEqual(parse(graph), graph)
})

test('每个版本是独立草稿，只有一个根组合，连线和公开项只能引用版本内的拼图', () => {
  const graph = { ...draft({}, { outside: piece }), definitions: { def: definition(snapshot) } }
  assert.deepEqual(parse(graph), graph)
  for (const definitions of [
    null, [], { constructor: definition(snapshot) }, { def: definition() },
    { def: { ...definition(snapshot), extra: true } }, { def: { ...definition(snapshot), name: ' ' } },
  ]) assert.throws(() => parse({ ...graph, definitions }), /定义|definitions/)
  for (const invalid of [
    null, draft({}), draft({ a: group(), b: group() }), draft({ root: group() }, { extra: piece }),
    draft({ root: invoke('root', 'def') }), { ...snapshot, comments: {} }, { ...snapshot, definitions: {} },
    { ...snapshot, layout: { outside: { x: 1, y: 2 } } },
    draft({ root: { ...group(), interface: { params: { 'outside.count': '行数' } } } }),
    ...['outside', 'head', 'head.missing'].map(data =>
      draft({ root: group('head') }, { head: { ...piece, inputs: { data } } })),
  ]) assert.throws(() => parse({ ...graph, definitions: { def: definition(snapshot, invalid) } }), /def.*第 2 版/)
})

test('调用要锁定已有版本，映射必须包含根组合，不能越界、重复或混用普通拼图和组合', () => {
  const withCall = call => ({
    ...draft({ g: { ...group('a', 'b'), call }, b: group() }, { a: piece, outside: piece }),
    definitions: { def: definition(snapshot) },
  })
  const valid = call('def', 'g', { head: 'a', sub: 'b' })
  assert.deepEqual(parse(withCall(valid)), withCall(valid))
  for (const invalid of [
    null, {}, { ...valid, extra: true }, call('toString', 'g'), call('missing', 'g'),
    ...[0, 2, 1.5, '1', true].map(version => ({ ...valid, version })),
    ...[null, [], {}, { root: 'b' }].map(bindings => ({ ...valid, bindings })),
    ...[{ head: 'outside' }, { tail: 'a' }, { head: 'b' }, { sub: 'a' }, { head: 1 }, { toString: 'a' }]
      .map(bindings => ({ ...valid, bindings: { ...valid.bindings, ...bindings } })),
  ]) assert.throws(() => parse(withCall(invalid)), /groups.g.call/)
})

test('所有历史版本都要检查循环，画布上的调用也不能直接或间接嵌套自己', () => {
  const definitions = {
    a: { ...definition(snapshot, nested('b')), name: '取样' },
    b: { ...definition(nested('a'), snapshot), name: '清洗' },
  }
  assert.throws(() => parse({ ...draft({}), definitions: { a: definition(nested('a')) } }), /循环/)
  assert.throws(() => parse({ ...draft({}), definitions }), /循环.*取样 → 清洗 → 取样/)
  const repeated = draft({
    a: { ...group('middle'), call: call('def', 'a') }, middle: group('b'), b: invoke('b', 'def'),
  })
  assert.throws(() => parse({ ...repeated, definitions: { def: definition(snapshot) } }), /嵌套/)
  const version = { ...repeated, groups: { ...repeated.groups, root: group('a') } }
  assert.throws(() => parse({ ...draft({}), definitions: { def: definition(snapshot), x: definition(version) } }), /嵌套/)
})
