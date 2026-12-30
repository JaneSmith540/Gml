import type { Fields, ModelField } from './modelFields'

type Rule = Omit<ModelField, 'default'>

function count(label: string, min = 1, max?: number): Rule {
  return { label, number: 'int', min, max }
}

function positive(label: string): Rule {
  return { label, number: 'float', min: 0, minOpen: true }
}

// 默认值取自算法目录。只为含义明确的参数提供控件，列表、嵌套配置等仍可在 JSON 中编辑。
export function operationFields(method: string, defaults: Record<string, unknown>): Fields {
  const rules: Record<string, Rule> = {
    n_clusters: count('簇数'),
    eps: positive('邻域半径'),
    min_samples: count('最少样本数', method === 'OPTICS' ? 2 : 1),
    min_cluster_size: count('最小簇大小', 2),
    copy: { label: '复制输入数据', choices: [false, true] },
    n_components: count('成分数', 1, method === 'PLSSVD' ? 1 : 10000),
    n_best: count('保留成分数'),
    n_neighbors: count('近邻数量'),
    bandwidth: positive('带宽'),
    radius: { label: '近邻半径', number: 'float', min: 0 },
    shrinkage: { label: '收缩系数', number: 'float', min: 0, max: 1 },
    alpha: method === 'GraphicalLasso' ? { label: '正则化强度', number: 'float', min: 0 } :
      { label: '显著性水平', number: 'float', min: 0, max: 1 },
    cv: count('交叉验证折数', 2, ['GridSearchCV', 'RandomizedSearchCV'].includes(method) ? 20 : undefined),
    max_iter: count('最大迭代次数'),
    n_init: count('初始化次数'),
    perplexity: positive('困惑度'),
    threshold: method === 'VarianceThreshold' ? { label: '方差阈值', number: 'float', min: 0 } :
      { label: '二值化阈值', number: 'float' },
    k: count('保留特征数'),
    percentile: count('保留百分比', 1, 100),
    with_mean: { label: '减去均值', choices: [false, true] },
    with_std: { label: '除以标准差', choices: [false, true] },
    n_quantiles: count('分位点数量'),
    degree: count(method === 'SplineTransformer' ? '样条次数' : '多项式次数', 1, 20),
    n_knots: count('结点数', 2, 1000),
    n_bins: count('分箱数', 2, 10000),
    n_estimators: count('树的数量', 1, 1000),
    max_depth: count('树的最大深度'),
    sample_steps: count('采样步数', 1, 100),
    n_features: count('特征数', 1, 10000),
    max_features: count('最大特征数'),
    max_patches: count('每张图的图块数'),
    n_iter: count('抽样次数', 1, 256),
  }
  const fields: Fields = {}
  for (const [name, value] of Object.entries(defaults)) {
    const rule = rules[name]
    if (!rule || typeof value !== (rule.number ? 'number' : 'boolean')) continue
    fields[name] = { ...rule, default: value }
  }
  return fields
}
