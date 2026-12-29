import assert from 'node:assert/strict'
import test from 'node:test'
import { searchAlgorithms } from './algorithmSearch.ts'
import { algorithmOptions, modelFields, taskConflict } from './modelFields.ts'

const catalog = {
  execution: { binary: 'classification', multiclass: 'classification', regression: 'regression', quantile: 'quantile' },
  tasks: { classification: '分类', regression: '回归', binary: '二分类', multiclass: '多分类', quantile: '分位数回归' },
  modalities: { tabular: '表格' },
  providers: { sklearn: 'scikit-learn' },
  learningModes: { supervised: '监督学习' },
}
const labels = {
  RandomForestClassifier: '随机森林分类',
  RandomForestRegressor: '随机森林回归',
  KNeighborsClassifier: 'K 近邻分类',
  LogisticRegression: '逻辑回归',
  QuantileRegressor: '分位数回归',
  forest: '随机森林',
}
const forest = { provider: 'sklearn', learningMode: 'supervised', modalities: ['tabular'], aliases: ['rf'], group: '集成学习' }
const classifier = { ...forest, task: 'classification', tasks: ['binary', 'multiclass'] }
const models = {
  RandomForestClassifier: classifier,
  RandomForestRegressor: { ...forest, task: 'regression', tasks: ['regression'] },
  KNeighborsClassifier: { ...classifier, aliases: ['knn'], group: '最近邻' },
  QuantileRegressor: { ...forest, task: 'regression', tasks: ['regression', 'quantile'], aliases: [], group: '线性模型' },
  LogisticRegression: { ...classifier, aliases: ['lr'], group: '线性模型' },
}
const search = (query, keys = Object.keys(labels)) => searchAlgorithms(keys, query, labels, models, catalog)

test('固定细分任务后，搜索、任务标签和常用选项都遵守模型的支持范围', () => {
  const binary = { ...classifier, tasks: ['binary'], fields: { n_estimators: { default: 10 } } }
  const field = {
    options: Object.keys(labels),
    estimators: { ...models, RandomForestClassifier: binary },
    searchCatalog: catalog,
    shortcuts: { classification: { forest: 'RandomForestClassifier' }, regression: { forest: 'RandomForestRegressor' } },
  }
  const { options, estimators } = algorithmOptions(field, 'multiclass')
  assert.deepEqual(options, ['KNeighborsClassifier', 'LogisticRegression'])
  assert.deepEqual(estimators.LogisticRegression.tasks, ['multiclass'])
  assert.deepEqual(searchAlgorithms(options, '二分类', labels, estimators, catalog), [])
  assert.deepEqual(searchAlgorithms(options, '回归', labels, estimators, catalog), [])
  assert.deepEqual(searchAlgorithms(options, '逻辑回归', labels, estimators, catalog), ['LogisticRegression'])
  assert.deepEqual(searchAlgorithms(options, '多分类 lr', labels, estimators, catalog), ['LogisticRegression'])
  for (const name of ['forest', 'RandomForestClassifier']) {
    assert.equal(taskConflict(field, name, 'multiclass'), '二分类')
    assert.deepEqual(modelFields(field, name, 'multiclass'), {})
    for (const task of ['classification', 'binary']) {
      assert.ok(algorithmOptions(field, task).options.includes(name))
      assert.equal(taskConflict(field, name, task), undefined)
      assert.deepEqual(modelFields(field, name, task), binary.fields)
    }
  }
  assert.deepEqual(algorithmOptions(field, 'auto').estimators, field.estimators)
  assert.deepEqual(field.estimators.LogisticRegression.tasks, ['binary', 'multiclass'])
})

test('保留快捷项，优先显示完整匹配，忽略大小写、空格、下划线和连字符', () => {
  assert.deepEqual(search('随机 森林'), ['forest', 'RandomForestClassifier', 'RandomForestRegressor'])
  assert.deepEqual(search('RANDOM_Forest-ClassifiER'), ['RandomForestClassifier'])
  assert.deepEqual(search('R-F'), ['RandomForestClassifier', 'RandomForestRegressor'])
  assert.deepEqual(search('  '), Object.keys(labels))
})

test('分位数回归按任务筛选，普通回归仍能选中同一模型', () => {
  const field = { options: Object.keys(labels), estimators: models, searchCatalog: catalog }
  const { options, estimators } = algorithmOptions(field, 'quantile')
  assert.deepEqual(options, ['QuantileRegressor'])
  assert.deepEqual(estimators.QuantileRegressor.tasks, ['quantile'])
  assert.deepEqual(searchAlgorithms(options, 'sklearn quantile', labels, estimators, catalog), options)
  assert.deepEqual(searchAlgorithms(options, 'regression', labels, estimators, catalog), [])
  assert.deepEqual(algorithmOptions(field, 'regression').estimators.QuantileRegressor.tasks, ['regression'])
  assert.deepEqual(models.QuantileRegressor.tasks, ['regression', 'quantile'])
})

test('单独的任务关键词按任务标识或名称筛选，逻辑回归仍可按名称搜索', () => {
  assert.deepEqual(search('回归'), ['RandomForestRegressor', 'QuantileRegressor'])
  assert.deepEqual(search('regression sklearn'), ['RandomForestRegressor', 'QuantileRegressor'])
  assert.deepEqual(search('分位数回归'), ['QuantileRegressor'])
  assert.deepEqual(search('sklearn 分位数回归'), ['QuantileRegressor'])
  assert.deepEqual(search('quantile'), ['QuantileRegressor'])
  assert.deepEqual(search('sklearn logistic regression'), ['LogisticRegression'])
  assert.deepEqual(search('逻辑回归'), ['LogisticRegression'])
  assert.deepEqual(search('classification 逻辑回归'), ['LogisticRegression'])
  assert.deepEqual(search('binary lr'), ['LogisticRegression'])
})

test('按数据类型、来源、任务和算法组合搜索，所有关键词都要匹配', () => {
  assert.deepEqual(search('表格 sklearn 多分类 rf'), ['RandomForestClassifier'])
  assert.deepEqual(search('scikit-learn 回归 随机森林'), ['RandomForestRegressor'])
  assert.deepEqual(search('tabular knn 分类'), ['KNeighborsClassifier'])
  assert.deepEqual(search('监督学习 集成学习 binary'), ['RandomForestClassifier'])
  assert.deepEqual(search('rf 最近邻'), [])
  assert.deepEqual(search('rf', ['RandomForestRegressor']), ['RandomForestRegressor'])
})
