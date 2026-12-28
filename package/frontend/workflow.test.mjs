import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import test from 'node:test'
import { addPiece } from './selection.ts'
import { caption, starter } from './starter.ts'
import { modelContext, modelFields, modelInput, unsupportedOptions } from './modelFields.ts'
import { connect, disconnect, links, parseWorkflow, removeBlocks } from './workflow.ts'

const catalog = JSON.parse(execFileSync(process.env.GML_PYTHON ?? 'python', [
  '-B', '-X', 'utf8', '-m', 'package.nodes.editor',
], { cwd: new URL('../../', import.meta.url), encoding: 'utf8' }))
const parse = graph => parseWorkflow(JSON.stringify(graph), catalog)
const draft = nodes => ({ schemaVersion: 1, nodes })
const file = { type: 'dataset.File@1', params: { file: '样本.csv' } }
const first = { type: 'table.FirstRows@1' }
const fit = { type: 'table.Fit@1' }
const define = { type: 'model.Define@1', params: { algorithm: 'RandomForestClassifier' } }
const configure = { type: 'model.Configure@1', inputs: { definition: 'define' } }

test('选好算法后可以直接训练或先配置，断开连线时保留训练数据和本地参数', () => {
  const params = { algorithm: 'tree', kwargs: { criterion: 'entropy' }, seed: 26 }
  const original = draft({ define, configure, raw: file, fit: { ...fit, inputs: { data: 'raw' }, params } })
  const link = { input: 'definition', output: 'output', target: 'fit', source: 'define' }
  const direct = connect(original, catalog, link)
  const shared = parse(connect(direct, catalog, { ...link, source: 'configure' }))
  for (const graph of [direct, shared]) {
    const model = modelInput(graph, graph.nodes.fit, catalog)
    assert.equal(model.algorithm, define.params.algorithm)
    assert.equal(model.id, graph.nodes.fit.inputs.definition)
    assert.deepEqual(model.field, catalog[fit.type].params.algorithm)
    assert.ok(caption(graph.nodes.fit, catalog[fit.type]).includes(model.id))
    const next = disconnect(graph, { ...link, source: model.id })
    assert.deepEqual(next.nodes.fit, original.nodes.fit)
    assert.equal(modelInput(next, next.nodes.fit, catalog), undefined)
  }
})

test('只在模型入口自动连接模型定义，禁止重复配置或用未训练的模型预测', () => {
  const graph = draft({ define, configure, fit })
  const center = { x: 0, y: 0 }
  for (const source of ['define', 'configure']) {
    const added = addPiece(graph, catalog, fit.type, center, source)
    assert.deepEqual(added.graph.nodes[added.id].inputs, { definition: source })
    assert.throws(() => parse(draft({ ...graph.nodes, fit: { ...fit, inputs: { data: source } } })), /无法接到/)
    const infer = { type: 'table.Infer@1', inputs: { model: source } }
    assert.throws(() => parse(draft({ ...graph.nodes, infer })), /无法接到/)
  }
  const again = { ...configure, inputs: { definition: 'configure' } }
  assert.throws(() => parse(draft({ ...graph.nodes, again })), /无法接到/)
  const linked = { ...fit, inputs: { definition: 'configure' } }
  assert.throws(() => parse(draft({ fit: linked })), /fit.definition.*configure.*不存在/)
  const pending = parse(draft({ fit: linked, configure: { type: configure.type } }))
  const context = modelContext(pending, pending.nodes.fit, catalog)
  assert.equal(context.visible('algorithm'), false)
  assert.equal(context.model.field, undefined)
})

test('组合拼图只公开生效的模型设置，断开模型定义后恢复训练拼图的参数', () => {
  const graph = draft({
    define: { ...define, params: { algorithm: 'forest' } }, configure,
    fit: { ...fit, inputs: { definition: 'configure' }, params: { algorithm: 'tree' } },
  })
  const visible = (workflow, id) => {
    const block = workflow.nodes[id]
    const { visible } = modelContext(workflow, block, catalog)
    return Object.keys(catalog[block.type].params).filter(visible)
  }
  assert.deepEqual(visible(graph, 'fit'), ['target', 'exclude', 'task', 'oof_folds'])
  assert.deepEqual(visible(graph, 'configure'), ['max_depth', 'seed', 'kwargs'])
  const linear = draft({ ...graph.nodes, define: { type: 'model.Define@1' } })
  assert.deepEqual(visible(linear, 'configure'), ['seed', 'kwargs'])
  const next = disconnect(graph, { source: 'configure', target: 'fit', output: 'output', input: 'definition' })
  assert.deepEqual(visible(next, 'fit'), Object.keys(catalog[fit.type].params))
})

test('改选算法后标出不兼容的参数，保留各分支的 JSON 设置', () => {
  const kwargs = { n_estimators: 7, random_state: 1 }
  const branch = { ...configure, params: { kwargs } }
  const graph = draft({ define, configure: branch, other: configure })
  const { field, algorithm } = modelInput(graph, branch, catalog)
  assert.ok(modelFields(field, algorithm, 'auto').n_estimators)
  assert.deepEqual(unsupportedOptions(field, algorithm, 'auto', kwargs), [])
  const changed = { ...define, params: { algorithm: 'NuSVC' } }
  const next = parse(draft({ ...graph.nodes, define: changed }))
  const current = modelInput(next, next.nodes.configure, catalog)
  assert.ok(modelFields(current.field, current.algorithm, 'auto').kernel)
  assert.deepEqual(unsupportedOptions(current.field, current.algorithm, 'auto', kwargs), ['n_estimators'])
  assert.deepEqual(next.nodes.configure.params.kwargs, kwargs)
  assert.deepEqual(next.nodes.other, configure)
  assert.deepEqual(unsupportedOptions(field, 'linear', 'auto', { C: 1 }), [])
  assert.deepEqual(unsupportedOptions(field, 'linear', 'auto', { positive: true }), [])
  assert.deepEqual(unsupportedOptions(field, 'linear', 'auto', { C: 1, positive: true, fit_intercept: true }), ['C', 'positive'])
  assert.deepEqual(unsupportedOptions(field, 'linear', 'regression', { C: 1 }), ['C'])
})

test('在训练模型右侧追加评估分支，保留已有拼图和连线', () => {
  const original = starter('sklearn')
  const { graph, id } = addPiece(original, catalog, 'table.Evaluate@1', { x: 0, y: 0 }, 'fit')
  assert.equal(graph.layout[id].x, original.layout.report.x)
  assert.ok(graph.layout[id].y > original.layout.report.y)
  assert.deepEqual(graph.nodes[id].inputs, { data: 'fit.predictions' })
  assert.deepEqual(graph.nodes.report, original.nodes.report)
  assert.deepEqual(graph.layout.report, original.layout.report)
  assert.equal(links(graph, catalog).length, 7)
})

test('接法不唯一、端口不匹配、多输入或指定落点时不自动接线', () => {
  const graph = starter('sklearn')
  const center = { x: 300, y: 400 }
  const evaluate = 'table.Evaluate@1'
  for (const [source, type] of [['split', evaluate], ['report', evaluate], ['fit', 'table.Merge@1'], [undefined, evaluate]]) {
    const added = addPiece(graph, catalog, type, center, source)
    assert.equal(added.graph.nodes[added.id].inputs, undefined)
  }
  const placed = addPiece(graph, catalog, evaluate, center, 'fit', { x: 74, y: 525 })
  assert.deepEqual(placed.graph.layout[placed.id], { x: 0, y: 500 })
  assert.equal(placed.graph.nodes[placed.id].inputs, undefined)
})

test('默认工作流的每条连线都从左向右', () => {
  const graph = starter('sklearn')
  for (const { source, target } of links(graph, catalog)) {
    assert.ok(graph.layout[source].x < graph.layout[target].x, `${source} → ${target}`)
  }
})

test('允许空草稿和未接线拼图，保留中文 ID、布局、名称和参数', () => {
  assert.deepEqual(parse(draft({})), draft({}))
  const graph = {
    ...draft({ 原表: file, 取样: { ...first, name: '检查前 10 行' } }),
    layout: { 原表: { x: -10.5, y: 30 } },
  }
  assert.deepEqual(parse(graph), graph)
})

test('单出口写入拼图 ID，替换同一入口时保留原工作流', () => {
  const graph = draft({ raw: file, cut: { type: 'table.Split@1' }, head: first })
  const link = { source: 'raw', output: 'output', target: 'head', input: 'data' }
  const connected = connect(graph, catalog, link)
  assert.deepEqual(connected.nodes.head.inputs, { data: 'raw' })
  assert.deepEqual(links(parse(connected), catalog), [link])
  const replaced = connect(connected, catalog, { ...link, source: 'cut', output: 'second' })
  assert.equal(replaced.nodes.head.inputs.data, 'cut.second')
  assert.equal(connected.nodes.head.inputs.data, 'raw')
  assert.equal(graph.nodes.head.inputs, undefined)
})

test('训练拼图的默认出口可接预测新数据，验证连线复用预测表', () => {
  for (const ref of ['fit', 'fit.fitted', 'fit.predictions']) {
    const graph = parse(draft({
      fit,
      infer: { type: 'table.Infer@1', inputs: { model: 'fit' } },
      valid: { type: 'table.Predict@1', inputs: { data: ref } },
    }))
    const [model, prediction] = links(graph, catalog)
    assert.equal(model.output, 'fitted')
    assert.equal(prediction.output, 'predictions')
    assert.deepEqual(disconnect(graph, prediction).nodes.valid.inputs, {})
    assert.equal(graph.nodes.valid.inputs.data, ref)
  }
})

test('合并列可依次接收、替换和移除多个入口，保留剩余表的顺序', () => {
  const graph = draft({ a: fit, b: fit, c: fit, raw: file, merge: { type: 'table.Merge@1' } })
  const link = { output: 'predictions', target: 'merge', input: 'tables' }
  const added = ['a', 'b', 'c'].reduce((g, source) => connect(g, catalog, { ...link, source }), graph)
  const changed = connect(added, catalog, { ...link, index: 1, source: 'raw', output: 'output' })
  assert.deepEqual(changed.nodes.merge.inputs.tables, ['a.predictions', 'raw', 'c.predictions'])
  const middle = links(parse(changed), catalog)[1]
  assert.equal(middle.index, 1)
  const result = disconnect(changed, middle)
  assert.deepEqual(result.nodes.merge.inputs.tables, ['a.predictions', 'c.predictions'])
  assert.equal(added.nodes.merge.inputs.tables[1], 'b.predictions')
})

test('批量删除同步清理布局、单入口和多入口，不改变原图', () => {
  const graph = parse({
    ...draft({
      raw: file, fit, keep: first,
      head: { ...first, inputs: { data: 'raw' } },
      mix: { type: 'table.Merge@1', inputs: { tables: ['raw', 'fit.predictions', 'keep'] } },
    }),
    layout: { fit: { x: 1, y: 2 }, keep: { x: 0, y: 0 } },
  })
  const result = removeBlocks(graph, ['raw', 'fit'])
  assert.deepEqual(result.layout, { keep: { x: 0, y: 0 } })
  assert.deepEqual(result.nodes.head.inputs, {})
  assert.deepEqual(result.nodes.mix.inputs.tables, ['keep'])
  assert.equal(links(parse(result), catalog).length, 1)
  assert.equal(graph.nodes.mix.inputs.tables.length, 3)
  assert.ok(graph.layout.fit)
})

test('拒绝自身循环、间接循环和模型接入表格入口', () => {
  const graph = draft({ fit, a: first, b: { ...first, inputs: { data: 'a' } } })
  const link = { source: 'b', output: 'output', target: 'a', input: 'data' }
  assert.throws(() => connect(graph, catalog, link), /循环/)
  assert.throws(() => connect(graph, catalog, { ...link, source: 'a' }), /循环/)
  assert.throws(() => connect(graph, catalog, { ...link, source: 'fit', output: 'fitted' }), /无法接到/)
  assert.equal(graph.nodes.a.inputs, undefined)
})

test('重复字段报错，字符串内的花括号和引号不影响字段判断', () => {
  const text = '{"schemaVersion":1,"nodes":{"a":{"type":"dataset.File@1","\\u0074ype":"dataset.File@1"}}}'
  assert.throws(() => parseWorkflow(text, catalog), /重复.*type/)
  const graph = draft({ a: { ...file, name: '{"type":"样本"}' }, b: file })
  assert.deepEqual(parse(graph), graph)
})

test('导入时定位无效字段、损坏的引用、错误的端口和环', () => {
  const from = data => draft({ raw: file, head: { ...first, inputs: { data } } })
  assert.throws(() => parseWorkflow('{', catalog), /JSON/)
  assert.throws(() => parse({ ...draft({}), notes: 123 }), /notes/)
  assert.throws(() => parse({ ...draft({ raw: file }), layout: { raw: { y: 1 } } }), /layout.raw.x/)
  assert.throws(() => parse(draft({ constructor: first })), /拼图 ID/)
  assert.throws(() => parse(draft({ raw: { type: 'constructor' } })), /拼图库/)
  assert.throws(() => parse(from('toString')), /不存在/)
  assert.throws(() => parse(from('raw.output')), /单出口/)
  assert.throws(() => parse(from(['raw'])), /单个/)
  assert.throws(() => parse(from('head')), /循环/)
  assert.throws(() => parse(from('raw.missing')), /head.data/)
})
