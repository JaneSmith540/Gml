import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import test from 'node:test'
import { addPiece } from './selection.ts'
import { caption, starter, title } from './starter.ts'
import { searchAlgorithms } from './algorithmSearch.ts'
import { evaluationTargets, targetContext, targetNames, targetValue } from './targets.ts'
import { algorithmOptions, modelContext, modelFields, parseNumbers, shortcutModel, taskConflict, trainingParams } from './modelFields.ts'
import { quantileColumns, quantileWarning } from './quantiles.ts'
import { connect, disconnect, links, parseWorkflow, removeBlocks, restoreDraft } from './workflow.ts'

const catalog = JSON.parse(execFileSync(process.env.GML_PYTHON ?? 'python', [
  '-B', '-X', 'utf8', '-m', 'package.nodes.editor',
], { cwd: new URL('../../', import.meta.url), encoding: 'utf8' }))
const parse = graph => parseWorkflow(JSON.stringify(graph), catalog)
const draft = nodes => ({ schemaVersion: 1, nodes })
const file = { type: 'dataset.File@1', params: { file: '样本.csv' } }
const first = { type: 'table.FirstRows@1' }
const fit = { type: 'table.Fit@1' }
const define = {
  type: 'model.Define@1',
  params: { algorithm: 'RandomForestClassifier', max_depth: 3, seed: 17, kwargs: { n_estimators: 9 } },
}

test('清理草稿中的列概览及组合引用，不替下游改接原表', () => {
  const stats = { type: 'table.Profile@1', inputs: { data: 'source' } }
  const saved = {
    ...draft({ source: file, stats, sample: { ...first, inputs: { data: 'stats' } } }),
    layout: { stats: { x: 200, y: 20 } },
    groups: { group: { name: '统计', x: 1, y: 1, members: ['source', 'stats'] } },
  }
  assert.equal(catalog[stats.type], undefined)
  assert.throws(() => parse(saved), /拼图库/)
  const { graph, changed } = restoreDraft(JSON.stringify(saved), catalog)
  assert.equal(changed, true)
  assert.deepEqual(Object.keys(graph.nodes), ['source', 'sample'])
  assert.deepEqual(graph.groups.group.members, ['source'])
  assert.equal(graph.layout.stats, undefined)
  assert.deepEqual(graph.nodes.sample.inputs, {})
  assert.equal(restoreDraft(JSON.stringify(graph), catalog).changed, false)
})

test('模型拼图同时保存算法和参数，画布使用算法名并优先保留用户命名', () => {
  const piece = catalog[define.type]
  const { nodes } = parse(draft({ define }))
  assert.deepEqual(nodes.define, define)
  assert.equal(title(nodes.define, piece), '随机森林分类')
  assert.equal(title({ ...define, name: '花种分类器' }, piece), '花种分类器')
  assert.equal(title({ ...fit, params: define.params }, catalog[fit.type]), '训练模型')
  const { field, algorithm } = modelContext(nodes.define, piece)
  assert.ok(modelFields(field, algorithm, 'auto').n_estimators)
})

test('接入同一份模型定义供两路训练使用，断开一路时恢复原设置', () => {
  const params = { algorithm: 'tree', kwargs: { criterion: 'entropy' }, seed: 26 }
  const original = draft({ define, raw: file, fit: { ...fit, inputs: { data: 'raw' }, params }, other: fit })
  const link = { input: 'definition', output: 'output', target: 'fit', source: 'define' }
  const direct = connect(original, catalog, link)
  const graph = parse(connect(direct, catalog, { ...link, target: 'other' }))
  assert.ok(caption(graph.nodes.fit, catalog[fit.type]).includes('define'))
  assert.equal(modelContext(graph.nodes.fit, catalog[fit.type]).editable, false)
  const next = disconnect(graph, link)
  assert.deepEqual(next.nodes.fit, original.nodes.fit)
  assert.equal(next.nodes.other.inputs.definition, 'define')
  assert.deepEqual(next.nodes.define, define)
})

test('定义模型后只自动连接训练拼图的模型入口，不能接到数据或预测入口', () => {
  const graph = draft({ define, fit })
  const added = addPiece(graph, catalog, fit.type, { x: 0, y: 0 }, 'define')
  assert.deepEqual(added.graph.nodes[added.id].inputs, { definition: 'define' })
  assert.throws(() => parse(draft({ define, fit: { ...fit, inputs: { data: 'define' } } })), /无法接到/)
  const infer = { type: 'table.Infer@1', inputs: { model: 'define' } }
  assert.throws(() => parse(draft({ define, infer })), /无法接到/)
  assert.throws(() => parse(draft({ fit: { ...fit, inputs: { definition: 'define' } } })), /fit.definition.*define.*不存在/)
})

test('组合拼图从模型定义公开树深，接线后隐藏训练拼图的本地设置', () => {
  const visible = block => {
    const piece = catalog[block.type]
    return Object.keys(piece.params).filter(modelContext(block, piece).visible)
  }
  assert.deepEqual(visible(define), ['algorithm', 'max_depth', 'seed', 'kwargs'])
  assert.deepEqual(visible({ type: define.type }), ['algorithm', 'seed', 'kwargs'])
  const tree = { ...fit, params: { algorithm: 'tree' } }
  assert.deepEqual(visible(tree), ['task', 'modalities', 'target', 'exclude', 'algorithm', 'max_depth', 'seed', 'kwargs', 'oof_folds'])
  assert.deepEqual(visible({ ...tree, inputs: { definition: 'define' } }), ['task', 'modalities', 'target', 'exclude', 'oof_folds'])
})

test('时间序列和表格模型可以一起搜索，训练时只显示当前任务能用的算法', () => {
  const { task, algorithm } = catalog[fit.type].params
  assert.ok(task.options.includes('forecasting'))
  const all = algorithmOptions(catalog[define.type].params.algorithm, 'auto', true)
  const auto = algorithmOptions(algorithm, 'auto')
  const forecast = algorithmOptions(algorithm, 'forecasting')
  const names = ['DriftForecaster', 'NaiveForecaster', 'SeasonalNaiveForecaster']
  const find = (field, query) =>
    searchAlgorithms(field.options, query, algorithm.optionLabels, field.estimators, algorithm.searchCatalog)
  assert.deepEqual([...forecast.options].sort(), names)
  assert.deepEqual(find(all, '时间序列 GML').sort(), names)
  assert.deepEqual(find(all, '时间序列预测 周期'), ['SeasonalNaiveForecaster'])
  assert.deepEqual(find(auto, '时间序列'), [])
  assert.deepEqual(find(forecast, 'sklearn'), [])
  for (const name of names) {
    assert.equal(taskConflict(algorithm, name, 'auto'), '时间序列预测')
    assert.equal(taskConflict(algorithm, name, 'forecasting'), undefined)
    assert.deepEqual(modelFields(algorithm, name, 'forecasting').interval, {
      default: null, choices: [null, '80%', '90%', '95%'],
    })
  }
  for (const name of ['linear', 'tree', 'forest', 'RandomForestRegressor']) {
    assert.ok(all.options.includes(name) && auto.options.includes(name))
    assert.ok(taskConflict(algorithm, name, 'forecasting'))
  }
})

test('先选任务，再选输入。输入组合决定模型、可见列、算法筛选和参数', () => {
  const piece = catalog[fit.type]
  const task = piece.params.task
  assert.deepEqual(Object.keys(piece.params).slice(0, 3), ['task', 'modalities', 'target'])
  assert.deepEqual(task.families.map(item => item.label), [
    '分类', '回归', '时间序列预测', '目标检测', '分割', '实体识别', '匹配', '检索',
    '排序', '特征提取', '聚类', '降维', '异常检测', '密度估计',
  ])
  assert.deepEqual(task.families[0].tasks.map(item => item.id), ['classification', 'binary', 'multiclass', 'multilabel'])
  assert.deepEqual(task.families[1].tasks.map(item => item.id), ['regression', 'quantile', 'multioutput'])
  for (const { modalities, defaults } of piece.params.algorithm.searchCatalog.inputs) {
    for (const [task, name] of Object.entries(defaults)) {
      const block = { ...fit, params: { task, modalities: [...modalities].reverse() } }
      const { field, algorithm, visible } = modelContext(block, piece)
      assert.equal(algorithm, name)
      assert.equal(visible('text_column'), modalities.includes('text'))
      assert.equal(visible('image_column'), modalities.includes('image'))
      assert.equal(visible('exclude'), modalities.includes('tabular'))
      assert.equal(taskConflict(field, name, task), undefined)
      const { options, estimators } = algorithmOptions(field, task)
      assert.ok(options.includes(name))
      for (const model of Object.values(estimators)) assert.deepEqual(model.modalities, modalities)
    }
  }
})

test('浏览旧工作流保留原任务，修改任务或输入后保存规范任务和模态数组', () => {
  const piece = catalog[fit.type]
  const params = { task: 'text_classification', target: '星级', text_column: '内容', kwargs: { C: 2 } }
  const original = { ...fit, params }
  const block = parse(draft({ fit: original })).nodes.fit
  const { field, algorithm, task, modalities } = modelContext(block, piece)
  assert.equal(task, 'classification')
  assert.deepEqual(modalities, ['text'])
  assert.equal(taskConflict(field, algorithm, task), undefined)
  assert.ok(modelFields(field, algorithm, task).C)
  assert.deepEqual(block, original)
  assert.deepEqual(trainingParams(block, piece, 'task', 'binary'), { ...params, task: 'binary', modalities })
  assert.deepEqual(trainingParams(block, piece, 'modalities', ['image', 'text']),
    { ...params, task: 'classification', modalities: ['image', 'text'], algorithm })
  const image = { ...fit, params: { task: 'binary', modalities: ['image'] } }
  assert.deepEqual(trainingParams(image, piece, 'task', 'regression'), { task: 'regression', modalities: ['image'] })
  for (const task of ['auto', 'multilabel', 'quantile', 'multioutput', 'forecasting']) {
    assert.deepEqual(trainingParams(image, piece, 'task', task), { task })
  }
  assert.deepEqual(trainingParams(image, piece, 'modalities', ['tabular']), { task: 'binary' })
})

test('文本分类只使用文本模型，接入模型定义后仍可选择文本列和目标列', () => {
  const piece = catalog[fit.type]
  const { algorithm } = piece.params
  const name = 'TfidfLogisticRegression'
  const task = 'text_classification'
  const block = { ...fit, params: { task, target: '类别', text_column: '留言' } }
  assert.equal(modelContext(block, piece).algorithm, name)
  assert.match(caption(block, piece), /TF-IDF.*文本分类/)
  assert.deepEqual(algorithmOptions(algorithm, task).options, [name])
  assert.ok(taskConflict(algorithm, 'LogisticRegression', task))
  for (const other of ['auto', 'classification', 'multiclass', 'forecasting']) {
    assert.ok(!algorithmOptions(algorithm, other).options.includes(name))
    assert.equal(taskConflict(algorithm, name, other), '文本分类')
  }
  const all = algorithmOptions(catalog[define.type].params.algorithm, 'auto', true)
  const search = query => searchAlgorithms(all.options, query, algorithm.optionLabels, all.estimators, algorithm.searchCatalog)
  assert.deepEqual(search('文本 sklearn TF-IDF'), [
    name, 'TfidfRidge', 'PixelTfidfLogisticRegression', 'PixelTfidfRidge',
  ])
  assert.deepEqual(search('文本 分类'), [name, 'PixelTfidfLogisticRegression'])
  assert.deepEqual(search('text_classification'), [name])
  assert.deepEqual(search('图像+文本 二分类'), ['PixelTfidfLogisticRegression'])
  assert.deepEqual(search('文本 回归'), ['TfidfRidge', 'PixelTfidfRidge'])
  const linked = modelContext({ ...block, inputs: { definition: 'define' } }, piece)
  assert.deepEqual(Object.keys(piece.params).filter(linked.visible), ['task', 'modalities', 'target', 'text_column', 'oof_folds'])
})

test('文本回归只显示文本回归模型，保留表格岭回归的参数', () => {
  const piece = catalog[fit.type]
  const { algorithm } = piece.params
  const task = 'text_regression'
  const block = { ...fit, params: { task, target: '价格', text_column: '描述' } }
  const context = modelContext(block, piece)
  assert.equal(context.algorithm, 'TfidfRidge')
  assert.ok(context.visible('text_column') && !context.visible('exclude'))
  assert.deepEqual(algorithmOptions(algorithm, task).options, ['TfidfRidge'])
  assert.equal(taskConflict(algorithm, 'TfidfRidge', 'regression'), '文本回归')
  assert.equal(taskConflict(algorithm, 'TfidfLogisticRegression', task), '文本分类')
  const fields = modelFields(algorithm, 'TfidfRidge', task)
  assert.equal(fields.alpha.default, 1)
  assert.ok(!fields.solver && modelFields(algorithm, 'Ridge', 'regression').solver)
})

test('图像分类只显示图像模型，接入模型定义后仍可选图片列', () => {
  const piece = catalog[fit.type]
  const { algorithm } = piece.params
  const name = 'PixelLogisticRegression'
  const task = 'image_classification'
  const block = { ...fit, params: { task, image_column: '图片', target: '类别' } }
  assert.equal(modelContext(block, piece).algorithm, name)
  assert.deepEqual(algorithmOptions(algorithm, task).options, [name])
  assert.equal(taskConflict(algorithm, name, 'classification'), '图像分类')
  assert.equal(taskConflict(algorithm, 'TfidfLogisticRegression', task), '文本分类')
  const all = algorithmOptions(catalog[define.type].params.algorithm, 'auto', true)
  assert.deepEqual(searchAlgorithms(all.options, '图像 分类',
    algorithm.optionLabels, all.estimators, algorithm.searchCatalog), [name, 'PixelTfidfLogisticRegression'])
  const linked = modelContext({ ...block, inputs: { definition: 'define' } }, piece)
  assert.deepEqual(Object.keys(piece.params).filter(linked.visible), ['task', 'modalities', 'target', 'image_column', 'oof_folds'])
})

test('图文联合分类同时使用图片列和文本列，单模态任务不能选图文模型', () => {
  const piece = catalog[fit.type]
  const { algorithm } = piece.params
  const name = 'PixelTfidfLogisticRegression'
  const task = 'image_text_classification'
  const block = { ...fit, params: { task, target: '类别', image_column: '图片', text_column: '文本' } }
  assert.equal(modelContext(block, piece).algorithm, name)
  assert.deepEqual(algorithmOptions(algorithm, task).options, [name])
  for (const other of ['auto', 'classification', 'image_classification', 'text_classification']) {
    assert.equal(taskConflict(algorithm, name, other), '图文联合分类')
    assert.ok(!algorithmOptions(algorithm, other).options.includes(name))
  }
  const linked = modelContext({ ...block, inputs: { definition: 'define' } }, piece)
  assert.deepEqual(Object.keys(piece.params).filter(linked.visible), ['task', 'modalities', 'target', 'text_column', 'image_column', 'oof_folds'])
})

test('图文联合回归保留两列输入，只显示适用的岭回归模型和参数', () => {
  const piece = catalog[fit.type]
  const { algorithm } = piece.params
  const name = 'PixelTfidfRidge'
  const task = 'image_text_regression'
  const block = { ...fit, params: { task, target: '价格', image_column: '图片', text_column: '描述' } }
  assert.equal(modelContext(block, piece).algorithm, name)
  assert.deepEqual(algorithmOptions(algorithm, task).options, [name])
  assert.equal(taskConflict(algorithm, 'PixelTfidfLogisticRegression', task), '图文联合分类')
  for (const other of ['auto', 'regression', 'image_regression', 'text_regression', 'image_text_classification']) {
    assert.equal(taskConflict(algorithm, name, other), '图文联合回归')
    assert.ok(!algorithmOptions(algorithm, other).options.includes(name))
  }
  const fields = modelFields(algorithm, name, task)
  assert.equal(fields.alpha.default, 1)
  assert.ok(!fields.solver)
  const linked = modelContext({ ...block, inputs: { definition: 'define' } }, piece)
  assert.deepEqual(Object.keys(piece.params).filter(linked.visible), ['task', 'modalities', 'target', 'text_column', 'image_column', 'oof_folds'])
})

test('图像回归复用图片列，只显示适用的回归算法和参数', () => {
  const piece = catalog[fit.type]
  const { algorithm } = piece.params
  const task = 'image_regression'
  const block = { ...fit, params: { task, image_column: '图片', target: '目标值' } }
  const context = modelContext(block, piece)
  assert.equal(context.algorithm, 'PixelRidge')
  assert.ok(context.visible('image_column') && !context.visible('text_column'))
  assert.deepEqual(algorithmOptions(algorithm, task).options, ['PixelRidge'])
  assert.equal(taskConflict(algorithm, 'PixelRidge', 'regression'), '图像回归')
  assert.equal(taskConflict(algorithm, 'PixelLogisticRegression', task), '图像分类')
  assert.equal(modelFields(algorithm, 'PixelRidge', task).alpha.default, 1)
  const all = algorithmOptions(catalog[define.type].params.algorithm, 'auto', true)
  assert.deepEqual(searchAlgorithms(all.options, '图像 回归',
    algorithm.optionLabels, all.estimators, algorithm.searchCatalog), ['PixelRidge', 'PixelTfidfRidge'])
})

test('时间序列预测默认采用末值预测，接入模型后仍保留时间、标识、协变量和步数', () => {
  const piece = catalog[fit.type]
  const params = { task: 'forecasting', time_column: '日期', series_column: '门店', covariate_column: '促销', horizon: 2 }
  const block = { ...fit, params }
  assert.equal(modelContext(block, piece).algorithm, 'NaiveForecaster')
  assert.match(caption(block, piece), /末值预测.*时间序列预测/)
  const visible = node => Object.keys(piece.params).filter(modelContext(node, piece).visible)
  const inputs = ['task', 'modalities', 'target', 'time_column', 'series_column', 'covariate_column', 'horizon']
  assert.equal(piece.params.covariate_column.default, '')
  assert.ok(!visible(fit).includes('covariate_column'))
  assert.deepEqual(visible(block), [...inputs, 'algorithm', 'kwargs'])
  const seasonal = { algorithm: 'SeasonalNaiveForecaster', kwargs: { period: 3, interval: '90%' } }
  const source = { type: define.type, params: seasonal }
  const linked = { ...block, inputs: { definition: 'source' } }
  assert.deepEqual(visible(linked), inputs)
  assert.deepEqual(parse(draft({ source, linked })).nodes, { source, linked })
  const context = modelContext(source, catalog[source.type])
  assert.deepEqual(Object.keys(catalog[source.type].params).filter(context.visible), ['algorithm', 'kwargs'])
  const fields = modelFields(context.field, context.algorithm, 'auto', true)
  assert.equal(fields.period.default, 7)
  assert.ok(parseNumbers('0', fields.period).error)
  assert.deepEqual(fields, modelFields(piece.params.algorithm, context.algorithm, 'forecasting'))
  assert.deepEqual(visible({ ...fit, params: { ...params, ...seasonal } }), [...inputs, 'algorithm', 'kwargs'])
})

test('切换细分任务沿用分类参数，切到不兼容的任务后保留算法入口和原设置', () => {
  const piece = catalog[fit.type]
  const field = piece.params.algorithm
  const linear = modelFields(field, 'linear', 'classification')
  assert.equal(linear.max_iter.default, field.linearIterations)
  const params = { ...define.params, task: 'regression' }
  const { visible } = modelContext({ ...fit, params }, piece)
  assert.equal(taskConflict(field, params.algorithm, params.task), '分类')
  assert.ok(visible('algorithm') && visible('oof_folds'))
  for (const name of ['seed', 'max_depth', 'kwargs']) assert.ok(!visible(name))
  for (const task of ['binary', 'multiclass', 'multilabel']) {
    assert.equal(shortcutModel(field, 'linear', task), 'LogisticRegression')
    assert.deepEqual(modelFields(field, 'linear', task), linear)
    assert.equal(taskConflict(field, params.algorithm, task), undefined)
    const restored = modelContext({ ...fit, params: { ...params, task } }, piece)
    assert.ok(restored.visible('max_depth') && restored.visible('kwargs'))
    assert.ok(modelFields(field, params.algorithm, task).n_estimators)
  }
  assert.deepEqual(params, { ...define.params, task: 'regression' })
})

test('每个已登记的模型都能从实际任务和输入组合中按类名找到', () => {
  const { task, algorithm } = catalog[fit.type].params
  const seen = new Set()
  for (const { modalities, defaults } of algorithm.searchCatalog.inputs) {
    for (const key of Object.keys(defaults).filter(key => key !== 'auto')) {
      assert.ok(task.options.includes(key))
      const field = { ...algorithm, inputModalities: modalities }
      const { options, estimators } = algorithmOptions(field, key)
      assert.ok(options.includes(defaults[key]), key + ' ' + defaults[key])
      for (const id of Object.keys(estimators)) {
        const results = searchAlgorithms(options, id, field.optionLabels, estimators, field.searchCatalog)
        assert.ok(results.includes(id), key + ' ' + id)
        assert.equal(taskConflict(field, id, key), undefined)
        seen.add(id)
      }
    }
  }
  assert.deepEqual(seen, new Set(Object.keys(algorithm.estimators)))
})

test('多标签分类只列出支持的模型，单标签分类不会混入多标签任务词', () => {
  const { algorithm, task } = catalog[fit.type].params
  assert.ok(task.options.includes('multilabel'))
  const { options, estimators } = algorithmOptions(algorithm, 'multilabel')
  for (const name of ['linear', 'tree', 'forest', 'LogisticRegression', 'RandomForestClassifier']) {
    assert.ok(options.includes(name))
  }
  assert.ok(!options.includes('KNeighborsClassifier'))
  assert.equal(taskConflict(algorithm, 'KNeighborsClassifier', 'multilabel'), '二分类、多分类')
  assert.deepEqual(estimators.RandomForestClassifier.tasks, ['multilabel'])
  const single = algorithmOptions(algorithm, 'classification')
  assert.deepEqual(single.estimators.RandomForestClassifier.tasks, ['binary', 'multiclass'])
  const find = (field, query) => searchAlgorithms(field.options, query, algorithm.optionLabels, field.estimators, algorithm.searchCatalog)
  assert.deepEqual(find(algorithm, 'sklearn 多标签分类 rf'), ['RandomForestClassifier'])
  assert.deepEqual(find({ options, estimators }, 'multilabel lr'), ['LogisticRegression'])
  assert.deepEqual(find(single, '多标签分类'), [])
})

test('算法处理在画布上显示所选方法，重命名后仍能看到算法', () => {
  const type = 'table.SklearnOperation@1'
  const piece = catalog[type]
  assert.equal(title({ type }, piece), 'K 均值')
  assert.equal(title({ type, params: { method: 'PCA' } }, piece), '主成分分析')
  assert.match(caption({ type }, piece), /KMeans/)
  const block = { type, name: '客户分组', params: { method: 'DBSCAN' } }
  assert.equal(title(block, piece), '客户分组')
  assert.match(caption(block, piece), /DBSCAN/)
})

test('文本相似度保留配对列、阈值和下游表格连线', () => {
  const type = 'table.TextSimilarity@1'
  const piece = catalog[type]
  const params = { left_column: '原文', right_column: '改写', threshold: 0 }
  const compare = { type, inputs: { data: 'file' }, params }
  const graph = draft({ file, compare, head: { ...first, inputs: { data: 'compare' } } })
  assert.deepEqual(parse(graph), graph)
  assert.equal(caption({ type }, piece), '请选择两列文本')
  assert.equal(caption(compare, piece), '原文 ↔ 改写 · 匹配阈值 0')
})

test('提取特征仅通过处理后的特征传递目标列，特征表可以单独使用', () => {
  const type = 'table.ExtractFeatures@1'
  const params = { image_column: '图片', text_column: '描述', target: '价格' }
  const extract = { type, inputs: { data: 'file' }, params }
  const graph = parse(draft({ file, extract, fit: { ...fit, inputs: { data: 'extract.prepared' } } }))
  assert.equal(caption(extract, catalog[type]), '图片 + 描述')
  assert.deepEqual(targetContext(graph, 'fit'), { upstream: 'extract', inherited: '价格' })
  graph.nodes.fit.inputs.data = 'extract'
  assert.deepEqual(targetContext(parse(graph), 'fit'), { upstream: 'extract', inherited: '价格' })
  graph.nodes.fit.inputs.data = 'extract.train'
  assert.deepEqual(targetContext(parse(graph), 'fit'), { upstream: undefined, inherited: undefined })
})

test('多个目标沿用原始列名和顺序，自动评估只读取明确的多标签输出', () => {
  const labels = ['图书,杂志', '游戏']
  assert.equal(targetValue([]), '')
  assert.equal(targetValue([labels[0]]), labels[0])
  assert.deepEqual(targetNames(labels[0]), [labels[0]])
  const graph = starter('sklearn')
  graph.nodes.prep.params = { target: targetValue(labels) }
  graph.nodes.fit.params = { task: 'multilabel' }
  const restored = parse(graph)
  assert.deepEqual(targetContext(restored, 'fit'), { upstream: 'prep', inherited: labels })
  const targets = { task: 'multilabel', labels }
  assert.deepEqual(evaluationTargets(restored, 'report'), targets)
  const columns = ['实际_图书,杂志', '预测_图书,杂志']
  assert.equal(evaluationTargets(restored, 'report', { columns }), undefined)
  assert.deepEqual(evaluationTargets(restored, 'report', { columns, labels }), targets)
  assert.deepEqual(evaluationTargets(restored, 'report', { columns, ...targets }), targets)
  restored.nodes.report.params = { task: 'classification' }
  assert.equal(evaluationTargets(restored, 'report', { columns, labels }), undefined)
})

test('多目标回归可搜索兼容算法，和单目标回归共用同一模型的参数', () => {
  const { algorithm, task } = catalog[fit.type].params
  assert.ok(task.options.includes('multioutput'))
  const multiple = algorithmOptions(algorithm, 'multioutput')
  const single = algorithmOptions(algorithm, 'regression')
  for (const name of ['linear', 'tree', 'forest']) {
    assert.ok(multiple.options.includes(name))
    const key = shortcutModel(algorithm, name, 'multioutput')
    assert.equal(key, shortcutModel(algorithm, name, 'regression'))
    assert.deepEqual(multiple.estimators[key].tasks, ['multioutput'])
    assert.deepEqual(single.estimators[key].tasks, ['regression'])
    assert.deepEqual(modelFields(algorithm, name, 'multioutput'), modelFields(algorithm, name, 'regression'))
  }
  assert.ok(multiple.options.includes('Ridge'))
  assert.ok(!multiple.options.includes('QuantileRegressor'))
  assert.ok(!multiple.options.includes('RandomForestClassifier'))
  assert.equal(taskConflict(algorithm, 'QuantileRegressor', 'multioutput'), '回归、分位数回归')
  const find = (field, query) => searchAlgorithms(field.options, query, algorithm.optionLabels, field.estimators, algorithm.searchCatalog)
  assert.deepEqual(find(algorithm, 'sklearn 多目标回归 rf'), ['RandomForestRegressor'])
  assert.deepEqual(find(multiple, 'multioutput LinearRegression'), ['LinearRegression'])
  assert.deepEqual(find(single, '多目标回归'), [])
})

test('多目标回归从训练或上游读取全部目标，显式回归仍可单独评估一列', () => {
  const labels = ['制冷', '供暖']
  const targets = { task: 'multioutput', labels }
  const graph = starter('sklearn')
  graph.nodes.prep.params = { target: labels }
  graph.nodes.fit.params = { task: 'multioutput' }
  assert.deepEqual(evaluationTargets(parse(graph), 'report'), targets)
  graph.nodes.fit.inputs.data = 'source'
  graph.nodes.fit.params.target = labels
  assert.deepEqual(evaluationTargets(parse(graph), 'report'), targets)
  const columns = ['实际_制冷', '实际_供暖', '预测_制冷', '预测_供暖']
  const source = { columns, ...targets }
  assert.equal(evaluationTargets(graph, 'report', { columns }), undefined)
  graph.nodes.fit.params.task = 'auto'
  assert.equal(evaluationTargets(graph, 'report'), undefined)
  assert.deepEqual(evaluationTargets(graph, 'report', source), targets)
  graph.nodes.report.params = { task: 'regression' }
  assert.equal(evaluationTargets(graph, 'report', source), undefined)
})

test('分位数回归支持线性模型和单独定义的模型，切换任务不替换不兼容的树模型', () => {
  const { algorithm, task } = catalog[fit.type].params
  assert.ok(task.options.includes('quantile'))
  const { options } = algorithmOptions(algorithm, 'quantile')
  assert.ok(options.includes('linear') && options.includes('QuantileRegressor'))
  for (const name of ['tree', 'forest']) {
    assert.ok(!options.includes(name))
    assert.equal(taskConflict(algorithm, name, 'quantile'), '分类、多标签分类、回归、多目标回归')
    assert.deepEqual(modelFields(algorithm, name, 'quantile'), {})
  }
  const field = modelFields(algorithm, 'linear', 'quantile').quantile
  const source = catalog[define.type].params.algorithm
  assert.equal(field.default, 0.5)
  assert.deepEqual(modelFields(source, 'QuantileRegressor', 'auto', true).quantile, field)
  assert.deepEqual(modelFields(algorithm, 'QuantileRegressor', 'quantile').quantile, field)
  assert.deepEqual(parseNumbers('0.7', field), { value: 0.7 })
  assert.deepEqual(parseNumbers('0.9, 0.5，0.1', field), { value: [0.9, 0.5, 0.1] })
  for (const text of ['', '0', '1', '-1', '0.1,0.10', '0.5,', '0.1,NaN', '1e400']) {
    assert.ok(parseNumbers(text, field).error, text)
  }
  assert.deepEqual(parseNumbers('4', { number: 'int', list: true }), { value: [4] })
})

test('普通回归保留单个分位数，已设多个分位数时提示用户切换任务', () => {
  const field = catalog[fit.type].params.algorithm
  const name = 'QuantileRegressor'
  const options = { quantile: [0.1, 0.5, 0.9] }
  assert.equal(quantileWarning('quantile', name, options), undefined)
  for (const task of ['auto', 'regression']) {
    const { quantile } = modelFields(field, name, task)
    assert.deepEqual(parseNumbers('0.7', quantile), { value: 0.7 })
    assert.match(parseNumbers('0.1, 0.9', quantile).error, /分位数回归/)
    assert.equal(quantileWarning(task, name, { quantile: 0.7 }), undefined)
    assert.match(quantileWarning(task, name, options), /分位数回归/)
    assert.match(quantileWarning(task, 'linear', { quantile: 0.7 }), /移除/)
  }
  assert.deepEqual(options.quantile, [0.1, 0.5, 0.9])
})

test('评估预测列默认包含全部分位数，不通过普通表格中的同名列猜测任务', () => {
  const graph = draft({
    fit: { ...fit, params: { task: 'quantile' } },
    report: { type: 'table.Evaluate@1', inputs: { data: 'fit.predictions' } },
  })
  const quantileColumnsInTable = ['分位数_0.1', '分位数_0.9']
  const source = { columns: ['实际值', ...quantileColumnsInTable], quantileColumns: quantileColumnsInTable }
  assert.deepEqual(quantileColumns(graph, 'report', 'predicted'), [])
  assert.deepEqual(quantileColumns(graph, 'report', 'predicted', source), quantileColumnsInTable)
  assert.equal(quantileColumns(graph, 'report', 'actual', source), undefined)
  assert.equal(quantileColumns(graph, 'report', 'predicted', { columns: source.columns }), undefined)
  graph.nodes.fit.params.task = 'regression'
  assert.equal(quantileColumns(graph, 'report', 'predicted'), undefined)
})

test('在训练模型右侧追加评估分支，保留已有拼图和连线', () => {
  const original = starter('sklearn')
  const { graph, id } = addPiece(original, catalog, 'table.Evaluate@1', { x: 0, y: 0 }, 'fit')
  assert.equal(graph.layout[id].x, original.layout.report.x)
  assert.ok(graph.layout[id].y > original.layout.report.y)
  assert.deepEqual(graph.nodes[id].inputs, { data: 'fit.predictions' })
  assert.deepEqual(graph.nodes.report, original.nodes.report)
  assert.deepEqual(graph.layout.report, original.layout.report)
  assert.equal(links(graph, catalog).length, 6)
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
