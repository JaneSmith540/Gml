import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { readFileSync } from 'node:fs'
import test from 'node:test'
import { canConnect, connectionWarning } from './ports.ts'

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
  assert.deepEqual(prep.outputs.rules, { kind: 'Model', capabilities: ['transform'] })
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
