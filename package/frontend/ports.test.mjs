import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { readFileSync } from 'node:fs'
import test from 'node:test'
import { canConnect, connectionWarning } from './ports.ts'
import { connect, parseWorkflow } from './workflow.ts'

test('读取后端声明，训练结果的两个出口分别连接模型和数据', () => {
  const file = process.env.GML_PORTS_JSON
  const json = file
    ? readFileSync(file, 'utf8')
    : execFileSync(process.env.GML_PYTHON ?? 'python', ['-B', '-X', 'utf8', '-m', 'package.nodes.ports'], {
        cwd: new URL('../../', import.meta.url),
        encoding: 'utf8',
      })
  const catalog = JSON.parse(json.replace(/^\uFEFF/, ''))
  const fit = catalog['table.Fit@1']
  const infer = catalog['table.Infer@1']
  const merge = catalog['table.Merge@1']
  const prep = catalog['table.Prepare@1']
  assert.deepEqual(prep.outputs.rules, { kind: 'Model', capabilities: ['transform'], role: 'transformer', state: 'ready' })
  assert.deepEqual(fit.outputs.fitted, { kind: 'Model', capabilities: ['predict'], role: 'estimator', state: 'ready' })
  assert.deepEqual(fit.outputs.predictions.modalities, ['tabular'])
  assert.deepEqual(catalog['object.Model@1'].outputs.output, fit.outputs.fitted)
  assert.deepEqual(catalog['object.Data@1'].outputs.output, fit.outputs.predictions)
  assert.ok(!canConnect(prep, 'rules', infer, 'model'))
  assert.ok(canConnect(fit, 'predictions', catalog['table.Predict@1'], 'data'))
  assert.ok(canConnect(fit, 'fitted', infer, 'model'))
  assert.ok(canConnect(fit, undefined, infer, 'model'))
  assert.ok(canConnect(fit, 'predictions', infer, 'data'))
  assert.ok(canConnect(fit, 'predictions', merge, 'tables'))
  assert.ok(!canConnect(fit, 'predictions', infer, 'model'))
  assert.ok(!canConnect(fit, 'fitted', infer, 'data'))
  assert.ok(!canConnect(fit, 'fitted', merge, 'tables'))
  assert.ok(canConnect(merge, undefined, infer, 'data'))
  assert.ok(!canConnect(catalog['table.Split@1'], undefined, infer, 'data'))
})

test('按与 Python 共用的端口样例核对完整模态、角色、状态、模型库和能力', () => {
  const file = new URL('../../tests/port_pairs.json', import.meta.url)
  const { types, pairs } = JSON.parse(readFileSync(file, 'utf8'))
  for (const [from, to, allowed] of pairs) {
    const source = { outputs: { output: types[from] } }
    const target = { inputs: { item: [types[to]] } }
    assert.equal(canConnect(source, undefined, target, 'item'), allowed, from + ' → ' + to)
  }
})

test('模型必须具备全部指定能力，可以多提供能力', () => {
  const model = (...capabilities) => ({ kind: 'Model', capabilities })
  const source = { outputs: { output: model('transform', 'sample', 'fit') }, inputs: {} }
  const target = {
    inputs: { ok: [model('predict'), model('sample', 'transform')], missing: [model('sample', 'predict')] },
    outputs: {},
  }
  assert.ok(canConnect(source, undefined, target, 'ok'))
  assert.ok(!canConnect(source, 'output', target, 'missing'))
})

test('数据结构要匹配，未知的端口不能连线', () => {
  const data = format => ({ kind: 'Data', format })
  const source = { outputs: { first: data('Table'), second: data('Matrix') }, inputs: {} }
  const target = { inputs: { data: [data('Matrix')] }, outputs: {} }
  assert.ok(canConnect(source, 'second', target, 'data'))
  assert.ok(!canConnect(source, 'first', target, 'data'))
  assert.ok(!canConnect(source, 'missing', target, 'data'))
  assert.ok(!canConnect(source, 'second', target, 'constructor'))
})

test('自定义类型不一致会提示，缺失端口不能连线，Any 接收任意对象', () => {
  const source = { outputs: { output: { kind: 'Data', format: 'RowIds' } } }
  const to = format => ({ advisory: true, inputs: { items: [{ kind: 'Data', format }] } })
  assert.ok(canConnect(source, 'output', to('Table'), 'items'))
  assert.match(connectionWarning(source, 'output', to('Table'), 'items'), /RowIds.*Table/)
  assert.equal(connectionWarning(source, 'output', to('Any'), 'items'), undefined)
  assert.equal(connectionWarning(source, 'output', to('RowIds'), 'items'), undefined)
  assert.equal(canConnect(source, 'missing', to('Any'), 'items'), false)
  assert.equal(canConnect(source, 'output', to('Any'), 'missing'), false)
})

test('手动接线和导入工作流都指出不兼容的端口、角色、状态、模型库或模态', () => {
  const model = extra => ({ kind: 'Model', capabilities: [], ...extra })
  const tensor = (...modalities) => ({ kind: 'Data', format: 'Tensor', modalities })
  for (const [provided, required, reason] of [
    [model({ role: 'optimizer' }), model({ role: 'loss' }), /优化器.*损失函数/],
    [model({}), model({ role: 'estimator' }), /模型.*预测器/],
    [model({ state: 'definition', capabilities: ['predict'] }), model({ state: 'ready', capabilities: ['predict'] }), /定义.*已就绪/],
    [model({ provider: 'sklearn' }), model({ provider: 'pytorch' }), /sklearn.*pytorch/],
    [tensor('text'), tensor('text', 'image'), /文本.*图像/],
  ]) {
    const catalog = {
      upstream: { contract: { outputs: { output: provided }, inputs: {} }, multipleInputs: {} },
      downstream: { contract: { inputs: { item: [required] }, outputs: {} }, multipleInputs: {} },
    }
    const graph = { schemaVersion: 1, nodes: { start: { type: 'upstream' }, end: { type: 'downstream' } } }
    const link = { source: 'start', output: 'output', target: 'end', input: 'item' }
    const check = error => {
      assert.match(error.message, /「start」无法接到「end.item」/)
      assert.match(error.message, reason)
      return true
    }
    assert.throws(() => connect(graph, catalog, link), check)
    graph.nodes.end.inputs = { item: 'start' }
    assert.throws(() => parseWorkflow(JSON.stringify(graph), catalog), check)
  }
})

test('旧自定义出口只按已有信息提示，明确不匹配时保留连线并告警', () => {
  const model = { kind: 'Model', capabilities: ['predict'] }
  const data = { kind: 'Data', format: 'Table' }
  for (const [legacy, required, mismatch, reason] of [
    [model, { ...model, state: 'ready' }, { ...model, state: 'definition' }, /定义.*已就绪/],
    [model, { ...model, state: 'ready' }, { ...model, capabilities: ['transform'] }, /transform.*predict/],
    [data, { ...data, modalities: ['tabular'] }, { ...data, modalities: ['text'] }, /文本.*表格/],
  ]) {
    const source = { advisory: true, outputs: { old: legacy, wrong: mismatch, any: { kind: 'Data', format: 'Any' } } }
    const target = { inputs: { item: [required] } }
    assert.equal(connectionWarning(source, 'old', target, 'item'), undefined)
    assert.equal(connectionWarning(source, 'any', target, 'item'), undefined)
    assert.ok(canConnect(source, 'wrong', target, 'item'))
    assert.match(connectionWarning(source, 'wrong', target, 'item'), reason)
    const builtin = { ...source, advisory: false }
    assert.ok(!canConnect(builtin, 'old', target, 'item'))
    assert.match(connectionWarning(builtin, 'old', { ...target, advisory: true }, 'item'), /仍可运行/)
  }
})
