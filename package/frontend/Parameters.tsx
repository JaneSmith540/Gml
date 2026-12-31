import { useEffect, useState } from 'react'
import { ArrowUpRight, ChevronRight, SlidersHorizontal, Settings2 } from 'lucide-react'
import { OperationPicker, type OperationFields } from './OperationPicker'
import { operationFields } from './operationFields'
import { AlgorithmPicker } from './AlgorithmPicker'
import { ColumnPicker, ColumnSelect, columnMode, TargetSelect, useColumns, type ColumnInput } from './ColumnPicker'
import { FilePicker } from './FilePicker'
import { ColumnRules, scalingOptions, defaultFormula } from './ColumnRules'
import { ModelParameters } from './ModelParameters'
import { InputPicker, TaskMetrics, TaskPicker, type TaskFamily } from './TaskPicker'
import { shortcutModel, modelContext, modelFields, taskConflict, trainingParams, type ModelCatalog } from './modelFields'
import { quantileColumns, quantileWarning } from './quantiles'
import { evaluationTargets, targetContext } from './targets'
import { mirrorKind } from './objectRefs'
import { canUpload } from './runtime'
import type { Start } from './starter'
import type { Block, Param, Piece, Workflow } from './workflow.ts'

type Props = {
  id: string
  graph: Workflow
  workspace?: Start
  busy: boolean
  select?: (id: string) => void
  published?: Record<string, string>
  modelSource?: React.ReactNode
  piece: Piece
  change: (patch: Partial<Block>) => void
}

type Field = Param & ModelCatalog & Partial<OperationFields> & { min?: number; max?: number; placeholder?: string; families?: TaskFamily[] }

function readValue(text: string, field: Field) {
  if (field.kind === 'kwargs') {
    try {
      const value: unknown = JSON.parse(text, (_, item) => {
        if (typeof item === 'number' && !Number.isFinite(item)) throw Error()
        return item
      })
      if (value && typeof value === 'object' && !Array.isArray(value)) return { value }
    } catch {
      return { error: '请检查 JSON 的双引号、括号、逗号和数字。' }
    }
    return { error: '请用花括号填写 JSON 对象。没有参数时填 {}。' }
  }
  if (field.kind === 'int' || field.kind === 'float') {
    const value = Number(text)
    if (!text.trim() || !Number.isFinite(value)) return { error: '请填写数字。' }
    if (field.kind === 'int' && !Number.isSafeInteger(value)) return { error: '请填写整数。' }
    if (field.min !== undefined && value < field.min) return { error: `请填写不小于 ${field.min} 的数。` }
    if (field.max !== undefined && value > field.max) return { error: `请填写不大于 ${field.max} 的数。` }
    return { value }
  }
  if (field.kind === 'file' && /[\\/]/.test(text)) return { error: '请只填文件名，不含目录。' }
  return { value: text }
}

type FieldProps = { id: string; dataset: boolean; field: Field; value: unknown; save: (value: unknown) => void; picker?: ColumnInput; task: string; define: boolean }

function Parameter({ id, dataset, field, value, save, picker, task, define }: FieldProps) {
  const { kind, options, optionLabels } = field
  const text = kind === 'kwargs' ? JSON.stringify(value ?? {}, null, 2) : String(value ?? '')
  const [draft, setDraft] = useState<string>()
  useEffect(() => setDraft(undefined), [text])

  // 一次填写只提交一次，未通过校验的草稿保留在输入框中。
  const parsed = draft === undefined ? undefined : readValue(draft, field)
  const entry = {
    id,
    value: draft ?? text,
    'aria-invalid': Boolean(parsed?.error),
    onChange: (event: React.ChangeEvent<HTMLInputElement | HTMLTextAreaElement>) => {
      setDraft(event.target.value)
    },
    onBlur: () => {
      if (!parsed || parsed.error) return
      if (draft !== text) save(parsed.value)
      setDraft(undefined)
    },
  }

  if (field.operations && field.tasks) {
    return <OperationPicker {...field} operations={field.operations} tasks={field.tasks}
      id={id} value={text} save={save} />
  }
  if (field.families?.length) {
    return <TaskPicker {...field} families={field.families} id={id} value={task} save={save} />
  }
  let control
  if (kind === 'file' && canUpload) {
    control = <FilePicker key={text} id={id} name={text} save={save} />
  } else if (field.estimators && field.searchCatalog) {
    control = <AlgorithmPicker {...field} estimators={field.estimators} searchCatalog={field.searchCatalog}
      id={id} value={text} task={task} define={define} save={save} />
  } else if (kind === 'choice') {
    control = <select id={id} value={text} onChange={event => save(event.target.value)}>
      {options?.map(key => {
        const label = optionLabels?.[key] ?? key
        return <option key={key} value={key} title={label}>{dataset ? label.split(' · ')[0] : label}</option>
      })}
    </select>
  } else if (kind === 'bool') {
    control = <input id={id} type="checkbox" checked={value === true}
      onChange={event => save(event.target.checked)} />
  } else if (kind === 'kwargs') {
    control = <textarea {...entry} rows={4} spellCheck={false} />
  } else if (kind === 'int' || kind === 'float') {
    control = <input {...entry} type="number" min={field.min} max={field.max} placeholder={field.placeholder}
      step={kind === 'int' ? 1 : 'any'} />
  } else {
    control = <input {...entry} type="text" placeholder={kind === 'file' ? '例如 data.csv' : undefined} />
  }

  return <div className="field">
    <label htmlFor={id} title={field.help}>{field.label}</label>
    {control}
    {picker && !parsed?.error && <ColumnPicker {...picker} value={value} save={save} />}
    {parsed?.error && <small role="alert">{parsed.error} 此项尚未应用。</small>}
    {kind === 'file' && !canUpload && <small>只填数据目录中的文件名。运行时用 --data-dir 指定目录。</small>}
  </div>
}

// 标准化公式优先于两个开关。沿用组合已公开的参数名，让内外两处共用同一个下拉框。
function prepareFields(graph: Workflow, id: string, piece: Piece) {
  const fields = { ...piece.params }
  const useMinmax = Object.values(graph.groups ?? {}).some(group => group.interface?.params?.[id + '.minmax'])
  delete fields[useMinmax ? 'standardize' : 'minmax']
  fields[useMinmax ? 'minmax' : 'standardize'] = {
    kind: 'choice', label: '标准化方法', default: 'zscore',
    options: Object.keys(scalingOptions), optionLabels: scalingOptions,
    help: 'Z-score 按均值和标准差转换。Min-Max 将第一张表的数值缩放到 0 至 1，第二张表的值可能超出这个范围。选「无」保留填补后的数值。',
  }
  if (graph.nodes[id].params?.formula == null) delete fields.formula
  return fields
}

function scalingMethod(params: Block['params']) {
  if (params?.formula != null) return 'custom'
  // 与执行器一致，两项都开启时优先使用 Min-Max。
  if (params?.minmax === true) return 'minmax'
  return params?.standardize === false ? 'none' : 'zscore'
}

// 公开参数和内部表单共用当前划分方式、所选算法和上游特征的判断。
function parameterContext(graph: Workflow, id: string, piece: Piece, publicOnly: boolean) {
  const block = graph.nodes[id]
  const context = modelContext(block, piece)
  const method = block.params?.method ?? piece.params.method?.default
  const { upstream, inherited } = targetContext(graph, id)
  const fields = block.type === 'table.Prepare@1' ? prepareFields(graph, id, piece) : piece.params
  const entries = Object.entries(fields).filter(([name, field]) => {
    if (block.type === 'table.FeatureImportance@1' && name !== 'method') return method === 'permutation'
    if (block.type === 'table.Split@1') {
      if (name === 'test_size') return method === 'holdout'
      if (name === 'folds' || name === 'fold') return method !== 'holdout'
      if (name === 'seed') return method !== 'time_rolling_window'
    }
    if (!context.visible(name)) return false
    if (publicOnly && field.kind === 'column' && ((upstream && name === 'target') || evaluationTargets(graph, id))) return false
    if (upstream && context.train && name === 'exclude') {
      return !publicOnly && !!block.params?.exclude
    }
    return true
  })
  return { block, context, upstream, inherited, entries }
}

export function availableParameters(graph: Workflow, id: string, piece: Piece): Record<string, Param> {
  if (mirrorKind(graph.nodes[id].type)) return {}
  return Object.fromEntries(parameterContext(graph, id, piece, true).entries)
}

export function Parameters({ id, graph, workspace, busy, piece, change, select, published, modelSource }: Props) {
  const { block, context, upstream, inherited, entries } = parameterContext(graph, id, piece, !!published)
  const { train, define, field: algorithmField, algorithm, task, modalities, editable } = context
  const taskField: Field | undefined = piece.params.task
  const methodField: Field | undefined = piece.params.method
  const method = String(block.params?.method ?? methodField?.default)
  const operations = methodField?.operations
  const operation = operations && Object.hasOwn(operations, method) ? operations[method] : undefined
  const settings = operation ? operationFields(method, operation.defaults) :
    editable && algorithmField ? modelFields(algorithmField, algorithm, task, define) : {}
  const shortcut = editable && algorithmField?.estimators && !Object.hasOwn(algorithmField.estimators, algorithm)
  const options = block.params?.kwargs ?? {}
  const warning = train && editable && quantileWarning(task, algorithm, options)
  // 与训练和预览一致。额外参数中的 max_depth 可以是 null，表示不限深度。
  const jsonDepth = editable && typeof options === 'object' && 'max_depth' in options
  const structured = Object.keys(settings).length && typeof options === 'object' && !Array.isArray(options)
  function isScaling(name: string) {
    return block.type === 'table.Prepare@1' && (name === 'standardize' || name === 'minmax')
  }
  function save(name: string, value: unknown) {
    if (isScaling(name)) {
      const params: Record<string, unknown> = {
        ...block.params, standardize: value === 'zscore', minmax: value === 'minmax',
      }
      if (value === 'custom') params.formula = defaultFormula
      else delete params.formula
      change({ params })
      return
    }
    const params = train && (name === 'task' || name === 'modalities')
      ? trainingParams(block, piece, name, value) : { ...block.params, [name]: value }
    if (name === 'column_rules' && value === undefined) delete params.column_rules
    // 修改树深时只移除同名覆盖，保留其余模型参数。公开参数和内部表单共用这次编辑。
    if (name === 'max_depth' && jsonDepth) {
      params.kwargs = Object.fromEntries(Object.entries(options).filter(([key]) => key !== 'max_depth'))
    }
    // 不把上个算法的专用选项传给新模型，整次切换可一次撤销。
    if (editable && name === 'algorithm' && value !== algorithm) delete params.kwargs
    if (block.type === 'table.SklearnOperation@1' && name === 'method') delete params.kwargs
    if (name === 'task' && shortcut && task !== 'auto' && structured && params.kwargs &&
        !taskConflict(algorithmField, algorithm, String(value)) &&
        shortcutModel(algorithmField, algorithm, task) !== shortcutModel(algorithmField, algorithm, String(value))) {
      // 保留通用设置和用户填写的分位数。分位数与新任务冲突时，由用户决定是否移除。
      const common = modelFields(algorithmField, algorithm, 'auto')
      params.kwargs = Object.fromEntries(Object.entries(options).filter(([key]) =>
        key === 'quantile' || !Object.hasOwn(settings, key) || Object.hasOwn(common, key)))
    }
    if ((editable || operation) && params.kwargs && !Object.keys(params.kwargs).length) delete params.kwargs
    change({ params })
  }
  const fields = entries.filter(([name]) => !published || Object.hasOwn(published, name))
    .map(([name, field]) => {
      const dataset = block.type === 'dataset.Sklearn@1' && name === 'dataset'
      const label = published?.[name] ?? (dataset ? '数据集' : field.label)
      const current = name === 'algorithm' && algorithmField ? algorithmField : field
      return { name, field: { ...current, label }, dataset, mode: columnMode(block, name, field) }
    })
  const hasColumns = fields.some(({ mode, field, name }) => mode || field.kind === 'column' || name === 'column_rules')
  const { trigger, columns, pending } = useColumns(graph, id, hasColumns ? workspace : undefined, busy)
  const targets = evaluationTargets(graph, id, columns)
  const upstreamLabel = upstream && graph.nodes[upstream].type === 'table.ExtractFeatures@1' ? '提取特征' : '处理特征'
  const editTarget = `在${upstreamLabel}中修改目标列`
  // 上游特征拼图只锁定目标列。时间、序列标识和文本等列始终从原表选择。
  const raw = columns && { columns: columns.rawColumns ?? columns.columns }
  // 「选列与改名」也使用对象参数，按用途分组，保留常用的选列控件。
  const extra = ({ name }: typeof fields[number]) => name === 'kwargs'
    || ((train || block.type === 'table.Split@1') && ['seed', 'oof_folds', 'max_depth'].includes(name))
  const advanced = fields.filter(extra)
  const edited = advanced.some(({ name, field }) => name === 'kwargs' ? Object.keys(options).length > 0 :
    block.params?.[name] !== undefined && block.params[name] !== field.default)

  const tuning = !!structured && <details className="fold tuning" open={operation ? true : undefined}>
    <summary title={shortcut && task === 'auto' ? '任务未定时只显示分类和回归通用的参数' : undefined}>
      <SlidersHorizontal />{operation ? '常用参数' : '模型参数'}
      <span>{Object.keys(options).length ? '已修改' : '默认'}</span><ChevronRight />
    </summary>
    <ModelParameters key={operation ? method : algorithm + ':' + task} fields={settings} compact={!!operation}
      options={options as Record<string, unknown>}
      save={options => save('kwargs', options)} />
  </details>

  function render({ name, field, dataset, mode }: typeof fields[number]) {
    const key = `${id}:${block.type}:${name}:${name === 'kwargs' && operation ? method : ''}`
    const inputId = `param-${id}-${name}`
    if (block.type === 'table.Prepare@1' && name === 'column_rules') {
      return <ColumnRules key={key} label={field.label} source={columns} pending={pending}
        params={block.params ?? {}} fields={piece.params} scaling={scalingMethod(block.params)}
        save={value => save(name, value)} />
    }
    if (field.kind === 'modalities' && algorithmField?.searchCatalog) {
      return <InputPicker key={key} id={inputId} {...field} catalog={algorithmField.searchCatalog}
        task={task} modalities={modalities} save={value => save(name, value)} />
    }
    if (field.kind === 'column' && targets) {
      const { task, labels } = targets
      const term = task === 'multioutput' ? '目标' : '标签'
      if (name === 'predicted' && (!published || Object.hasOwn(published, 'actual'))) return null
      const custom = ['actual', 'predicted'].some(key =>
        block.params?.[key] !== undefined && block.params[key] !== piece.params[key].default)
      return <div key={key} className="field">
        <label>{term}列</label>
        <small>按列配对，评估全部{term}{labels.length ? '（' + labels.join('、') + '）' : ''}。</small>
        {custom && <small role="alert">请先清除单列设置，或切换到「{task === 'multioutput' ? '回归' : '分类'}」单独评估。
          <button onClick={() => {
            const params = { ...block.params }
            delete params.actual
            delete params.predicted
            change({ params })
          }}>清除单列设置</button>
        </small>}
      </div>
    }
    if (field.kind === 'column') return <div key={key} className="field">
      <label htmlFor={inputId} title={field.help}>{field.label}</label>
      <div className="column-select">
        {name === 'target' && (train || block.type === 'table.Prepare@1' || block.type === 'table.ExtractFeatures@1') ?
          <TargetSelect id={inputId} field={field} source={columns} locked={!!upstream} pending={pending}
            train={train} task={task} inherited={inherited} value={block.params?.[name]} save={value => save(name, value)} /> :
          <ColumnSelect id={inputId} field={field} source={train ? raw : columns} locked={false} pending={pending}
            quantiles={quantileColumns(graph, id, name, columns)}
            value={String(block.params?.[name] ?? field.default ?? '')} save={value => save(name, value)} />}
        {name === 'target' && upstream && select && <button title={editTarget} aria-label={editTarget}
          onClick={() => select(upstream)}><ArrowUpRight /></button>}
      </div>
    </div>
    if (pending && mode === 'multiple') return <div key={key} className="field">
      <label>{field.label}</label><input disabled placeholder="正在读取列名…" />
    </div>
    const preparedFeatures = block.type === 'table.Prepare@1' && name === 'exclude' && !!columns?.columns.length
    if (mode === 'multiple' && columns && (columns.target === undefined || preparedFeatures)) return <div key={key} className="field">
      <label title={field.help}>{field.label}</label>
      <ColumnPicker label={field.label} mode={mode} source={columns} exclude={name === 'exclude'}
        value={block.params?.[name]} save={value => save(name, value)} />
    </div>
    const value = isScaling(name) ? scalingMethod(block.params) : name === 'algorithm' ? algorithm :
      name === 'max_depth' && jsonDepth ? options.max_depth : block.params?.[name] ?? field.default
    const control = <Parameter key={key} id={inputId} dataset={dataset}
      field={name === 'max_depth' && jsonDepth && value === null ? { ...field, placeholder: '不限' } : field}
      value={value} task={task} define={define}
      picker={mode === 'pairs' && columns ? { mode, source: columns } : undefined}
      save={value => save(name, value)} />
    if (!published && block.type === 'table.Prepare@1' && name === 'numeric') return <div key={key}>
      <h4 className="rule-title">默认设置</h4>
      {control}
    </div>
    if (block.type === 'table.Prepare@1' && name === 'formula') return <div key={key} className="scaling-formula">
      {control}
      <small>{field.help}</small>
    </div>
    if (!published && train && name === 'algorithm') return <div key={key}>
      {control}
      {warning && <small role="alert">{warning}
        {shortcut && <button onClick={() => save('kwargs',
          Object.fromEntries(Object.entries(options).filter(([key]) => key !== 'quantile')))}>移除分位数</button>}
      </small>}
      {tuning}
    </div>
    if (published || operation || !structured) return control
    if (name === 'kwargs') return <details key={key + algorithm} className="model-json">
      <summary>编辑模型参数 JSON</summary>{control}
    </details>
    return control
  }
  if (published) return <>{trigger}{fields.map(render)}</>
  return <>
    {trigger}
    {fields.filter(item => !extra(item)).map(render)}
    {modelSource}
    {train && taskField?.families && <TaskMetrics families={taskField.families} task={task} />}
    {(define || operation) && tuning}
    {define ? advanced.map(render) : !!advanced.length && <details className="fold extra">
      <summary><Settings2 />高级参数<span>{edited ? '已修改' : ''}</span><ChevronRight /></summary>
      {advanced.map(render)}
    </details>}
  </>
}
