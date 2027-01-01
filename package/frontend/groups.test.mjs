import assert from 'node:assert/strict'
import test from 'node:test'
import { detach, publish, removeDefinition, switchVersion } from './definitions.ts'
import { canvasView } from './canvasView.ts'
import { children, GroupSelectionError, groupPieces, leafIds, movePieces, parents, ungroup } from './groups.ts'
import { addPiece, copyPieces, pastePieces } from './selection.ts'
import { pieceHeight, starter } from './starter.ts'
import { links, parseWorkflow, removeBlocks } from './workflow.ts'

const table = { kind: 'Data', format: 'Table' }
const first = 'table.FirstRows@1'
const model = { kind: 'Model', capabilities: ['predict'] }
const catalog = {
  'dataset.File@1': {
    label: '数据文件', params: {}, inputLabels: {}, outputLabels: { output: '数据表' },
    contract: { inputs: {}, outputs: { output: table } },
  },
  [first]: {
    inputLabels: { data: '原始表格' }, outputLabels: { output: '截取后的表格' },
    params: { count: { label: '保留行数', kind: 'int' } }, multipleInputs: {},
    contract: { inputs: { data: [table] }, outputs: { output: table } },
  },
  'table.Fit@1': {
    label: '训练模型', params: {}, inputLabels: {}, outputLabels: { fitted: '模型', predictions: '预测表' },
    contract: { inputs: {}, outputs: { fitted: model, predictions: table }, defaultOutput: 'fitted' },
  },
  'table.Infer@1': {
    label: '预测新数据', params: {}, inputLabels: { model: '模型' }, multipleInputs: {}, outputLabels: { output: '表格' },
    contract: { inputs: { model: [model] }, outputs: { output: table } },
  },
  'table.Merge@1': {
    inputLabels: { tables: '数据表' }, outputLabels: { output: '合并表' },
    params: {}, multipleInputs: { tables: 2 }, contract: { inputs: { tables: [table] }, outputs: { output: table } },
  },
}
const file = { type: 'dataset.File@1' }
const group = (...members) => ({ members, name: '预处理', x: 10, y: -25 })
const parse = groups => parseWorkflow(JSON.stringify({ schemaVersion: 1, nodes: { raw: file }, groups }), catalog)

test('组合与普通拼图共用 ID 空间，每个成员只能属于一个组合且不能循环', () => {
  const groups = { outer: group('inner'), inner: group('raw') }
  assert.deepEqual(parse(groups).groups, groups)
  for (const [invalid, message] of [
    [{ constructor: group('raw') }, /拼图 ID/],
    [{ raw: group('raw') }, /ID/],
    [{ g: { ...group(), members: null } }, /members/],
    [{ g: { ...group(), members: 'raw' } }, /members/],
    [{ g: group('toString') }, /members/],
    [{ g: group('raw', 'raw') }, /重复/],
    [{ a: group('raw'), b: group('raw') }, /重复/],
    [{ g: group('g') }, /循环/],
    [{ a: group('b'), b: group('a') }, /循环/],
    [{ g: { ...group('raw'), name: ' ' } }, /name/],
    [{ g: { ...group('raw'), x: 1000001 } }, /groups.g.x/],
    [{ g: { ...group('raw'), y: null } }, /groups.g.y/],
    [{ g: { ...group('raw'), other: true } }, /other/],
  ]) assert.throws(() => parse(invalid), message)
  const deep = Object.fromEntries(Array.from({ length: 256 }, (_, i) => ['g' + i, group(i ? 'g' + (i - 1) : 'raw')]))
  assert.deepEqual(leafIds(parse(deep), ['g255']), ['raw'])
  assert.throws(() => parse({ ...deep, another: group('g255') }), /256/)
})

function withInterface(fields) {
  return parseWorkflow(JSON.stringify({
    schemaVersion: 1,
    nodes: { raw: file, cut: { type: first }, merge: { type: 'table.Merge@1' }, other: file },
    groups: {
      outer: { ...group('raw', 'cut', 'inner'), interface: fields },
      inner: { ...group('merge'), interface: { inputs: { 'merge.tables:0': '第一张表' } } },
    },
  }), catalog)
}

test('公开接口只能引用本组合内普通拼图的已声明字段，多输入用序号区分', () => {
  const fields = { inputs: { 'merge.tables:2': null }, outputs: { 'cut.output': '结果' }, params: { 'cut.count': '行数' } }
  assert.deepEqual(withInterface(fields).groups.outer.interface, fields)
  for (const invalid of [
    null, { extra: {} }, { params: [] }, { inputs: null }, { inputs: { 'cut.data:0': null } },
    { outputs: { 'merge.output:0': '合并表' } }, { outputs: { 'cut.unknown': null } },
    { outputs: { 'inner.output': '子组合' } }, { outputs: { 'other.output': '组外' } },
    { params: { 'cut.count': null } }, { params: { 'cut.toString': '文本' } },
    { params: { 'cut.count': ' ' } }, { params: { 'cut.count': '列'.repeat(41) } },
    { outputs: { 'raw.output': '结果\n表' } }, { inputs: { 'merge.tables': '漏写序号' } },
    ...['01', '-1', '2.5', '2:3', '9007199254740992'].map(index => ({ inputs: { ['merge.tables:' + index]: null } })),
  ]) assert.throws(() => withInterface(invalid), /groups\.outer\.interface/)
})

test('副本重写每层接口引用，删除内部成员时保留其他成员的设置', () => {
  const source = withInterface({
    inputs: { 'merge.tables:0': '特征', 'cut.data': null },
    outputs: { 'merge.output': null }, params: { 'cut.count': '行数' },
  })
  const { graph } = pastePieces(source, copyPieces(source, ['outer']))
  assert.deepEqual(graph.groups.outer2.interface, {
    inputs: { 'merge2.tables:0': '特征', 'cut2.data': null },
    outputs: { 'merge2.output': null }, params: { 'cut2.count': '行数' },
  })
  assert.deepEqual(graph.groups.inner2.interface.inputs, { 'merge2.tables:0': '第一张表' })
  const removed = removeBlocks(graph, ['merge2'])
  assert.equal(removed.groups.inner2.interface, undefined)
  assert.deepEqual(removed.groups.outer2.interface, { inputs: { 'cut2.data': null }, params: { 'cut2.count': '行数' } })
  assert.deepEqual(removed.groups.outer.interface, source.groups.outer.interface)
  assert.deepEqual(parseWorkflow(JSON.stringify(removed), catalog), removed)
})

test('再次封装保留上层的公开接口，解除内层封装不改动上层设置', () => {
  const source = withInterface({
    inputs: { 'merge.tables:0': '特征', 'cut.data': null },
    outputs: { 'raw.output': '原表', 'cut.output': '样本' }, params: { 'cut.count': '行数' },
  })
  source.nodes.merge.inputs = { tables: ['raw', 'cut'] }
  const { graph, id } = groupPieces(source, ['inner', 'cut'])
  assert.deepEqual(graph.groups[id].interface, {
    inputs: { 'merge.tables:0': '特征' }, outputs: { 'cut.output': '样本' }, params: { 'cut.count': '行数' },
  })
  assert.deepEqual(ungroup(graph, id).groups.outer, source.groups.outer)
  assert.deepEqual(ungroup(source, 'inner').groups.outer.interface, source.groups.outer.interface)
})

test('在子画布封装、解封只改变组合层级，保留内部和跨层连线', () => {
  const original = starter('sklearn')
  const outer = groupPieces(original, ['split', 'prep', 'fit'])
  const { graph, id } = groupPieces(outer.graph, ['prep', 'fit'])
  assert.equal(graph.nodes, original.nodes)
  assert.deepEqual(children(graph), ['source', 'report', outer.id])
  assert.deepEqual(children(graph, outer.id), ['split', id])
  assert.deepEqual(children(graph, id), ['prep', 'fit'])
  assert.equal(parents(graph).get(id), outer.id)
  assert.deepEqual(leafIds(graph, [outer.id]), ['split', 'prep', 'fit'])
  assert.throws(() => groupPieces(graph, ['source', 'fit']), /同一层/)
  assert.throws(() => groupPieces(graph, ['source', 'source']), /两块/)
  assert.deepEqual(ungroup(graph, id), outer.graph)
  assert.deepEqual(ungroup(outer.graph, outer.id), original)
})

test('跨过中间拼图时指出漏选项，补齐前不修改工作流', () => {
  const original = starter('sklearn')
  assert.throws(() => groupPieces(original, ['split', 'fit']), { missing: ['prep'] })
  assert.throws(() => groupPieces(original, ['report', 'split']), { missing: ['prep', 'fit'] })
  assert.deepEqual(original, starter('sklearn'))
  const { graph, id } = groupPieces(original, ['prep', 'fit'])
  assert.throws(() => groupPieces(graph, ['split', 'report']), { missing: [id] })
  const outer = groupPieces(original, ['split', 'prep', 'fit'])
  assert.throws(() => groupPieces(outer.graph, ['split', 'fit']), { missing: ['prep'] })
})

test('分支与多输入可一起封装，只共享外部上游的两块拼图不能直接封装', () => {
  const graph = { schemaVersion: 1, nodes: {
    raw: file, a: { type: first, inputs: { data: 'raw' } }, b: { type: first, inputs: { data: 'raw' } },
    join: { type: 'table.Merge@1', inputs: { tables: ['a', 'b', 'a'] } }, other: file,
  } }
  assert.throws(() => groupPieces(graph, ['a', 'b']), { missing: [] })
  assert.throws(() => groupPieces(graph, ['a', 'raw', 'other']), GroupSelectionError)
  assert.deepEqual(groupPieces(graph, ['b', 'a', 'raw']).graph.groups.group.members, ['raw', 'a', 'b'])
  assert.deepEqual(groupPieces(graph, ['join', 'b', 'a']).graph.groups.group.members, ['a', 'b', 'join'])
  graph.nodes.join.inputs.tables.push('raw')
  assert.throws(() => groupPieces(graph, ['join', 'raw']), { missing: ['a', 'b'] })
})

test('旧工作流中跳过中间拼图的组合仍可打开和解除封装', () => {
  const nodes = { a: file, b: { type: first, inputs: { data: 'a' } }, c: { type: first, inputs: { data: 'b' } } }
  const graph = parseWorkflow(JSON.stringify({ schemaVersion: 1, nodes, groups: { g: group('a', 'c') } }), catalog)
  assert.deepEqual(ungroup(graph, 'g').nodes, nodes)
})

test('相连拼图即使摆放很远也能封装，移动外层后仍保留内层相对布局', () => {
  const original = starter('sklearn')
  const { fit, prep } = original.layout
  original.layout = { ...original.layout, prep: fit, fit: prep }
  const before = structuredClone(original)
  const inner = groupPieces(original, ['split', 'prep'])
  assert.notEqual(inner.graph.groups[inner.id].y, original.layout.fit.y)
  const outer = groupPieces(inner.graph, ['fit', inner.id])
  const { x, y } = outer.graph.groups[outer.id]
  const moved = movePieces(outer.graph, { [outer.id]: { x: x + 15, y: y + 200 } })
  const restored = ungroup(ungroup(moved, outer.id), inner.id)
  for (const id of ['split', 'fit', 'prep']) {
    assert.deepEqual(restored.layout[id], { x: original.layout[id].x + 15, y: original.layout[id].y + 200 })
  }
  assert.deepEqual(restored.layout.report, original.layout.report)
  assert.deepEqual(original, before)
})

test('先放空组合再进入编辑，端口跟随内容，清空后仍能再次添加', () => {
  const empty = starter('empty')
  const center = { x: 220, y: 125 }
  const { graph, id } = addPiece(empty, catalog, 'group', center)
  assert.deepEqual(graph.nodes, {})
  assert.deepEqual(children(graph), [id])
  assert.deepEqual(children(graph, id), [])
  assert.deepEqual(parseWorkflow(JSON.stringify(graph), catalog), graph)
  assert.deepEqual(ungroup(graph, id), empty)
  const view = canvasView(graph, catalog, [])
  assert.equal(view.cards.get(id).inputs.length, 0)
  assert.equal(view.cards.get(id).outputs.length, 0)
  assert.equal(canvasView(graph, catalog, [], id).cards.size, 0)
  const added = addPiece(graph, catalog, file.type, center, undefined, undefined, id)
  assert.deepEqual(children(added.graph, id), [added.id])
  assert.equal(canvasView(added.graph, catalog, []).cards.get(id).outputs[0].owner, added.id)
  const cleared = removeBlocks(added.graph, [added.id])
  assert.deepEqual(cleared.groups, graph.groups)
  assert.deepEqual(addPiece(cleared, catalog, file.type, center, undefined, undefined, id).graph, added.graph)
})

test('嵌套的空组合支持粘贴、取消封装和单独删除', () => {
  const center = { x: 0, y: 0 }
  const outer = addPiece(starter('empty'), catalog, 'group', center)
  const { graph, id } = addPiece(outer.graph, catalog, 'group', center, undefined, undefined, outer.id)
  assert.deepEqual(children(graph, outer.id), [id])
  const fragment = copyPieces(graph, [outer.id])
  const copied = pastePieces(graph, fragment)
  assert.deepEqual(copied.ids, ['group3'])
  assert.deepEqual(children(copied.graph, 'group3'), ['group4'])
  assert.deepEqual(children(copied.graph, 'group4'), [])
  assert.deepEqual(ungroup(graph, id), outer.graph)
  assert.deepEqual(removeBlocks(graph, [id]).groups, outer.graph.groups)
  assert.equal(removeBlocks(graph, [outer.id]).groups, undefined)
})

test('删除组合清理外部引用，清空内部拼图保留各层组合', () => {
  const outer = groupPieces(starter('sklearn'), ['split', 'prep', 'fit'])
  const { graph, id } = groupPieces(outer.graph, ['prep', 'fit'])
  const removed = removeBlocks(graph, [id])
  assert.deepEqual(children(removed, outer.id), ['split'])
  assert.deepEqual(removed.nodes.report.inputs, {})
  assert.equal(removed.layout.prep, undefined)
  const last = removeBlocks(graph, ['split', 'prep'])
  assert.deepEqual(children(last, id), ['fit'])
  const cleared = removeBlocks(last, ['fit'])
  assert.deepEqual(children(cleared, id), [])
  assert.deepEqual(children(cleared, outer.id), [id])
  assert.deepEqual(removeBlocks(cleared, [outer.id]), removeBlocks(graph, [outer.id]))
  assert.equal(removeBlocks(graph, [outer.id]).groups, undefined)
})

test('复制嵌套组合时重建成员 ID 和出口引用，单独复制内部拼图时去掉父级', () => {
  const outer = groupPieces(starter('sklearn'), ['split', 'prep', 'fit'])
  const { graph, id } = groupPieces(outer.graph, ['prep', 'fit'])
  const single = copyPieces(graph, ['fit'])
  assert.equal(single.groups, undefined)
  assert.deepEqual(single.nodes.fit.inputs, {})
  const inner = copyPieces(graph, [id])
  assert.deepEqual(children(inner), [id])
  const fragment = copyPieces(graph, [outer.id, 'report'])
  const pasted = pastePieces(graph, fragment, { x: 120, y: 500 }, id)
  assert.deepEqual(pasted.ids, ['report2', 'group3'])
  assert.deepEqual(children(pasted.graph, id), ['prep', 'fit', 'report2', 'group3'])
  assert.deepEqual(children(pasted.graph, 'group3'), ['split2', 'group4'])
  assert.deepEqual(children(pasted.graph, 'group4'), ['prep2', 'fit2'])
  assert.deepEqual(pasted.graph.nodes.split2.inputs, {})
  assert.equal(pasted.graph.nodes.prep2.inputs.other, 'split2.second')
  assert.equal(pasted.graph.nodes.report2.inputs.data, 'fit2.predictions')
  assert.equal(pasted.graph.groups.group3.x, 120)
  assert.deepEqual(children(graph, id), ['prep', 'fit'])
})

test('子画布添加和粘贴只避让同层拼图，同时处理普通拼图与组合的 ID 冲突', () => {
  const original = parse({ firstrows: group('raw') })
  const { graph, id } = addPiece(original, catalog, first, { x: 0, y: 0 }, 'raw', undefined, 'firstrows')
  assert.equal(id, 'firstrows2')
  assert.deepEqual(graph.nodes[id].inputs, { data: 'raw' })
  assert.deepEqual(children(graph, 'firstrows'), ['raw', id])
  assert.deepEqual(children(graph), ['firstrows'])
  const other = parse({ firstrows2: group('raw') })
  const duplicate = pastePieces(graph, other, { x: 10, y: -25 })
  assert.deepEqual(duplicate.ids, ['firstrows3'])
  assert.notEqual(duplicate.graph.groups.firstrows3.y, -25)
  assert.deepEqual(children(duplicate.graph, 'firstrows3'), ['raw2'])
  const dropped = addPiece(graph, catalog, first, { x: 0, y: 0 }, undefined, { x: 74, y: 25 }, 'firstrows')
  assert.ok(dropped.graph.layout[dropped.id].y >= 76)
})

test('嵌套组合按可见端口的高度避让，副本和新增拼图不会压住原卡片', () => {
  const measure = (graph, scope) => canvasView(graph, catalog, links(graph, catalog), scope).cards
  const obstacle = { schemaVersion: 1, nodes: { spot: file }, layout: { spot: { x: 0, y: 90 } } }
  const original = {
    ...obstacle, nodes: { ...obstacle.nodes, a: file, b: file, c: file,
      d: { type: first, inputs: { data: 'a' } }, e: file, f: file, g: file },
    groups: {
      left: { ...group('a', 'b', 'c'), x: -230, y: 0 },
      right: { ...group('d', 'e', 'f', 'g'), x: 230, y: 0 },
    },
  }
  const { graph, id } = groupPieces(original, ['left', 'right'], measure)
  const { x, y } = graph.groups[id]
  assert.ok(y >= obstacle.layout.spot.y + pieceHeight(1))
  const fragment = copyPieces(graph, [id])
  const pasted = pastePieces(obstacle, fragment, { x, y: 0 }, undefined, measure)
  assert.equal(pasted.graph.groups[id].y, y)
  const duplicate = pastePieces(graph, fragment, undefined, undefined, measure)
  assert.ok(duplicate.graph.groups[duplicate.ids[0]].y >= y + pieceHeight(6))
  const added = addPiece(graph, catalog, file.type, { x, y }, undefined, undefined, undefined, measure)
  assert.ok(added.graph.layout[added.id].y >= y + pieceHeight(6))
})

test('删去其他画布上的拼图不会改变组合内的默认位置', () => {
  const graph = { schemaVersion: 1, nodes: { a: file, b: file, c: { type: first, inputs: { data: 'b' } } } }
  const { graph: grouped } = groupPieces(graph, ['b', 'c'])
  const changed = removeBlocks(grouped, ['a'])
  assert.deepEqual(changed.layout, { b: { x: 230, y: 0 }, c: { x: 460, y: 0 } })
  assert.equal(grouped.layout, undefined)
})

const validate = graph => parseWorkflow(JSON.stringify(graph), catalog)
function makeDefinition() {
  const graph = {
    schemaVersion: 1,
    nodes: {
      raw: file,
      one: { type: first, inputs: { data: 'raw' }, params: { count: 3 } },
      two: { type: first, inputs: { data: 'one' } },
      after: { type: first, inputs: { data: 'two' } },
      branch: { type: first, inputs: { data: 'one' } },
    },
    groups: {
      g: { ...group('one', 'two'), interface: { inputs: { 'one.data': '训练表' }, params: { 'one.count': '行数' } } },
    },
  }
  return validate(publish(graph, 'g', catalog))
}

function addCall(graph, id = 'g', version = 1, scope) {
  const type = 'definition:' + graph.groups[id].call.definition + ':' + version
  const next = addPiece(graph, catalog, type, { x: 50, y: 70 }, undefined, undefined, scope)
  return validate(next.graph)
}

test('从拼图库调用使用定义默认值，复制使用本次修改，二者都只保留内部接线', () => {
  const graph = makeDefinition()
  graph.nodes.one.params.count = 7
  const next = addCall(graph)
  const call = next.groups.g2.call
  assert.equal(call.definition, graph.groups.g.call.definition)
  assert.deepEqual(call.bindings, { g: 'g2', one: 'one2', two: 'two2' })
  assert.equal(next.nodes.one2.params.count, 3)
  assert.deepEqual(next.nodes.one2.inputs, {})
  assert.equal(next.nodes.two2.inputs.data, 'one2')
  assert.equal(next.groups.g2.interface.params['one2.count'], '行数')
  const card = canvasView(next, catalog, links(next, catalog)).cards.get('g2')
  assert.equal(card.inputs[0].label, '训练表')
  assert.equal(card.outputs.length, 2)
  const copy = validate(pastePieces(graph, copyPieces(graph, ['g'])).graph)
  assert.equal(copy.nodes.one2.params.count, 7)
  assert.deepEqual(copy.groups.g2.call, call)
  assert.equal(copyPieces(graph, ['raw']).definitions, undefined)
  assert.throws(() => addCall(graph, 'g', 1, 'g'), /嵌套调用/)
})

test('从另一次调用发布新版本，切换时按绑定保留原接线、位置和调用名', () => {
  const graph = addCall(makeDefinition())
  graph.nodes.one2.params.count = 9
  graph.groups.g.name = '基准'
  const next = validate(publish(graph, 'g2', catalog))
  const library = next.definitions[next.groups.g.call.definition]
  assert.equal(library.versions[0].nodes.one.params.count, 3)
  assert.equal(library.versions[1].nodes.one.params.count, 9)
  assert.equal(next.groups.g.call.version, 1)
  assert.equal(next.nodes.one.params.count, 3)
  const updated = validate(switchVersion(next, 'g', 2, catalog))
  assert.deepEqual(links(updated, catalog), links(graph, catalog))
  assert.equal(updated.groups.g.name, '基准')
  assert.equal(updated.groups.g.x, graph.groups.g.x)
  assert.equal(updated.nodes.one.params.count, 9)
  assert.equal(switchVersion(updated, 'g', 1, catalog).nodes.one.params.count, 3)
  const changed = validate(publish(removeBlocks(updated, ['two2']), 'g2', catalog))
  assert.throws(() => switchVersion(changed, 'g', 3, catalog), /无法保留.*two.*after/)
  assert.equal(changed.nodes.after.inputs.data, 'two')
  const nested = removeBlocks(changed, ['after'])
  nested.groups.parent = { ...group('g'), interface: { outputs: { 'two.output': '样本' } } }
  assert.throws(() => switchVersion(nested, 'g', 3, catalog), /失去公开项「样本」/)
  nested.groups.parent.interface.outputs['two.output'] = null
  assert.equal(validate(switchVersion(nested, 'g', 3, catalog)).groups.parent.interface, undefined)
})

test('嵌套调用跨工作流粘贴携带依赖，解封、删成员或解除关联不改动已保存的版本', () => {
  let graph = makeDefinition()
  const inner = graph.groups.g.call.definition
  const outer = groupPieces(graph, ['g', 'after'])
  outer.graph.groups[outer.id].name = '外层'
  graph = validate(publish(outer.graph, outer.id, catalog))
  const fragment = copyPieces(graph, [outer.id])
  assert.equal(Object.keys(fragment.definitions).length, 2)
  const pasted = validate(pastePieces(starter('empty'), fragment).graph)
  const next = addCall(pasted, outer.id)
  assert.equal(next.groups.g2.call.definition, inner)
  assert.equal(next.groups.g2.call.bindings.one, 'one2')
  const changed = validate(removeBlocks(ungroup(next, 'g2'), ['two2']))
  assert.deepEqual(changed.definitions, graph.definitions)
  assert.throws(() => removeDefinition(detach(changed, 'g'), inner), /外层/)
  const onlyLibrary = removeBlocks(graph, [outer.id])
  assert.throws(() => removeDefinition(onlyLibrary, inner), /外层/)
  const conflict = structuredClone(fragment)
  conflict.definitions[inner].versions[0].nodes.one.params.count = 55
  assert.throws(() => pastePieces(graph, conflict), /冲突/)
})

test('多输入调用切版保留原序号，拒绝让组内连线挤占前面的外部位置', () => {
  const graph = {
    schemaVersion: 1,
    nodes: { raw: file, a: file, m: { type: 'table.Merge@1', inputs: { tables: ['a', 'raw', 'raw'] } } },
    groups: { g: group('a', 'm') },
  }
  const next = validate(publish(publish(graph, 'g', catalog), 'g', catalog))
  const updated = validate(switchVersion(next, 'g', 1, catalog))
  assert.deepEqual(updated.nodes.m.inputs.tables, ['a', 'raw', 'raw'])
  graph.nodes.m.inputs.tables = ['raw', 'a']
  assert.throws(() => publish(graph, 'g', catalog), /组内连线/)
})

test('自定义模型只能选择组内公开的训练出口，不能绕开内层设置', () => {
  const graph = {
    schemaVersion: 1,
    nodes: {
      fit: { type: 'table.Fit@1' }, other: { type: 'table.Fit@1' },
      infer: { type: 'table.Infer@1', inputs: { model: 'fit' } },
    },
    groups: { inner: group('fit', 'infer'), outer: { ...group('inner'), modelOutput: 'fit.fitted' } },
  }
  assert.throws(() => validate(graph), /公开模型出口/)
  graph.groups.inner.interface = { outputs: { 'fit.fitted': '模型' } }
  assert.deepEqual(validate(graph), graph)
  graph.groups.inner.interface.outputs['fit.fitted'] = null
  assert.throws(() => validate(graph), /公开模型出口/)
  delete graph.groups.inner.interface
  graph.groups.inner.modelOutput = 'fit.fitted'
  const card = canvasView(validate(graph), catalog, links(graph, catalog)).cards.get('outer')
  assert.ok(card.outputs.some(port => port.id === 'fit.fitted'))
  const nested = groupPieces(graph, ['fit', 'infer'])
  assert.equal(validate(nested.graph).groups[nested.id].modelOutput, undefined)
  assert.equal(nested.graph.groups[nested.id].interface.outputs['fit.fitted'], '训练好的模型')
  for (const invalid of ['other.fitted', 'fit.predictions', 'infer.fitted', 'fit', 'missing.fitted', null, 1]) {
    graph.groups.outer.modelOutput = invalid
    assert.throws(() => validate(graph), /modelOutput/)
  }
})

test('复制、调用、切换版本和删除时，模型出口始终对应本组的训练拼图', () => {
  const graph = {
    schemaVersion: 1, nodes: { fit: { type: 'table.Fit@1' } },
    groups: { g: { ...group('fit'), modelOutput: 'fit.fitted' } },
  }
  const saved = validate(publish(graph, 'g', catalog))
  const copied = validate(pastePieces(saved, copyPieces(saved, ['g'])).graph)
  assert.equal(copied.groups.g2.modelOutput, 'fit2.fitted')
  const called = addCall(saved)
  assert.equal(called.groups.g2.modelOutput, 'fit2.fitted')
  delete called.groups.g2.modelOutput
  const edited = validate(publish(called, 'g2', catalog))
  const switched = validate(switchVersion(edited, 'g', 2, catalog))
  assert.equal(switched.groups.g.modelOutput, undefined)
  assert.equal(validate(switchVersion(switched, 'g', 1, catalog)).groups.g.modelOutput, 'fit.fitted')
  assert.equal(validate(removeBlocks(saved, ['fit'])).groups.g.modelOutput, undefined)
})
