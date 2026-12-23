import { useEffect, useState } from 'react'
import { AlgorithmPicker, type Estimator } from './AlgorithmPicker'
import { ColumnPicker, columnMode, useColumns, type ColumnInput } from './ColumnPicker'
import { FilePicker } from './FilePicker'
import { canUpload } from './runtime'
import type { Start } from './starter'
import type { Block, Param, Piece, Workflow } from './workflow.ts'

type Props = {
  id: string
  graph: Workflow
  workspace?: Start
  busy: boolean
  piece: Piece
  change: (patch: Partial<Block>) => void
}

type Field = Param & { min?: number; max?: number; estimators?: Record<string, Estimator> }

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

type FieldProps = { id: string; field: Field; value: unknown; save: (value: unknown) => void; picker?: ColumnInput; task: string }

function Parameter({ id, field, value, save, picker, task }: FieldProps) {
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

  let control
  if (kind === 'file' && canUpload) {
    control = <FilePicker key={text} id={id} name={text} save={save} />
  } else if (field.estimators) {
    control = <AlgorithmPicker {...field} estimators={field.estimators} id={id} value={text} task={task} save={save} />
  } else if (kind === 'choice') {
    control = <select id={id} value={text} onChange={event => save(event.target.value)}>
      {options?.map(key => <option key={key} value={key}>{optionLabels?.[key] ?? key}</option>)}
    </select>
  } else if (kind === 'bool') {
    control = <input id={id} type="checkbox" checked={value === true}
      onChange={event => save(event.target.checked)} />
  } else if (kind === 'kwargs') {
    control = <textarea {...entry} rows={4} spellCheck={false} />
  } else if (kind === 'int' || kind === 'float') {
    control = <input {...entry} type="number" min={field.min} max={field.max}
      step={kind === 'int' ? 1 : 'any'} />
  } else {
    control = <input {...entry} type="text" placeholder={kind === 'file' ? '例如 data.csv' : undefined} />
  }

  return <div className="field">
    <label htmlFor={id}>{field.label}</label>
    {control}
    {picker && !parsed?.error && <ColumnPicker {...picker} value={value} save={save} />}
    {parsed?.error && <small role="alert">{parsed.error} 此项尚未应用。</small>}
    {kind === 'file' && !canUpload && <small>只填数据目录中的文件名。运行时用 --data-dir 指定目录。</small>}
    {field.help && <small>{field.help}</small>}
  </div>
}

export function Parameters({ id, graph, workspace, busy, piece, change }: Props) {
  const block = graph.nodes[id]
  const method = block.params?.method ?? piece.params.method?.default
  const task = String(block.params?.task ?? piece.params.task?.default ?? 'auto')
  const algorithmField: Field | undefined = piece.params.algorithm
  const algorithm = String(block.params?.algorithm ?? algorithmField?.default)
  const fields = Object.entries(piece.params).filter(([name]) => {
    if (block.type === 'table.Split@1') {
      if (name === 'test_size') return method === 'holdout'
      if (name === 'folds' || name === 'fold') return method !== 'holdout'
      if (name === 'seed') return method !== 'time_rolling_window'
    }
    if (block.type === 'table.Fit@1' && name === 'max_depth') {
      return algorithm === 'tree' || algorithm === 'forest' || algorithmField?.estimators?.[algorithm]?.maxDepth
    }
    return true
  }).map(([name, field]) => ({ name, field, mode: columnMode(block, name, field) }))
  const hasColumns = fields.some(({ mode }) => mode)
  const { trigger, columns } = useColumns(graph, id, hasColumns ? workspace : undefined, busy)
  return <>
    {trigger}
    {fields.map(({ name, field, mode }) => (
      <Parameter key={`${id}:${block.type}:${name}`} id={`param-${id}-${name}`} field={field}
        value={block.params?.[name] ?? field.default} task={task}
        picker={mode && columns ? { mode, source: columns, pieceType: block.type } : undefined}
        save={value => change({ params: { ...block.params, [name]: value } })} />
    ))}
  </>
}
