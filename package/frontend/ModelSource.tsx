import { ArrowUpRight } from 'lucide-react'
import { modelInput, unsupportedOptions } from './modelFields'
import { title } from './starter'
import type { Catalog, Workflow } from './workflow'

type Props = {
  id: string
  graph: Workflow
  catalog: Catalog
  task: string
  model: ReturnType<typeof modelInput>
  select: (id: string) => void
  clear: (keys: string[]) => void
}

export function ModelSource({ id, graph, catalog, task, model, select, clear }: Props) {
  const block = graph.nodes[id]
  function jump(key: string) {
    const node = graph.nodes[key]
    const name = title(node, catalog[node.type])
    return <button type="button" onClick={() => select(key)} aria-label={'前往「' + name + '」'}>
      <ArrowUpRight />{name} · {key}
    </button>
  }

  // 一块「选择模型」可以接多组参数。改选算法时保留每组配置，只提示需要检查的分支。
  if (block.type === 'model.Define@1') {
    return Object.entries(graph.nodes).map(([key, branch]) => {
      if (branch.type !== 'model.Configure@1' || branch.inputs?.definition !== id || !branch.params?.kwargs) return null
      const input = modelInput(graph, branch, catalog)
      if (!input?.field) return null
      const invalid = unsupportedOptions(input.field, input.algorithm, 'auto', branch.params.kwargs)
      return invalid.length ? <div className="model-source" key={key}>
        <small role="alert">已保留下游配置，请检查「{invalid.join('、')}」。</small>
        {jump(key)}
      </div> : null
    })
  }

  const configure = block.type === 'model.Configure@1'
  if (!model) return configure ? <small>请先连接「选择模型」，再调整算法参数。</small> : null
  const { field, source, algorithm } = model
  const selected = field?.estimators?.[algorithm]
  const config = configure ? block : source
  const invalid = field && config.type === 'model.Configure@1'
    ? unsupportedOptions(field, algorithm, task, config.params?.kwargs ?? {}) : []
  return <div className="model-source">
    {jump(model.id)}
    <small>{algorithm ? (field?.optionLabels?.[algorithm] ?? algorithm) : '模型由上游提供'}
      {!configure && ' · 断开模型连线后恢复本地设置'}</small>
    {source.type === 'model.Configure@1' && !source.inputs?.definition &&
      <small role="alert">请先为上游的「配置模型」连接「选择模型」。</small>}
    {selected && task !== 'auto' && task !== selected.task &&
      <small role="alert">上游算法仅适用于{field?.searchCatalog?.tasks[selected.task]}任务，请更换算法或预测任务。</small>}
    {!!invalid.length && <small role="alert">
      当前算法不支持这组参数，请检查「{invalid.join('、')}」。
      {configure && <button type="button" onClick={() => clear(invalid)}>清除不支持的参数</button>}
    </small>}
  </div>
}
