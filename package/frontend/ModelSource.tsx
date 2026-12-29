import { ArrowUpRight } from 'lucide-react'
import { title } from './starter'
import { modelContext, taskConflict } from './modelFields'
import { quantileWarning } from './quantiles'
import type { Catalog, Workflow } from './workflow'

type Props = {
  id: string
  graph: Workflow
  catalog: Catalog
  task: string
  select: (id: string) => void
}

export function ModelSource({ id, graph, catalog, task, select }: Props) {
  const source = graph.nodes[id]
  const piece = catalog[source.type]
  const name = title(source, piece)
  const { field, algorithm } = modelContext(source, piece)
  const requirement = field?.estimators?.[algorithm]?.requirement
  const conflict = field && taskConflict(field, algorithm, task)
  const warning = quantileWarning(task, algorithm, source.params?.kwargs)
  return <div className="model-source">
    <button type="button" onClick={() => select(id)} aria-label={'前往「' + name + '」'}>
      <ArrowUpRight />{name} · {id}
    </button>
    <small>在上游修改模型参数。断开连线后恢复本地设置。</small>
    {!conflict && requirement && <small className="model-requirement">{requirement}</small>}
    {conflict && <small role="alert">上游算法仅适用于{conflict}任务，请更换算法或预测任务。</small>}
    {!conflict && warning && <small role="alert">上游模型已设置分位数。{warning}</small>}
  </div>
}
