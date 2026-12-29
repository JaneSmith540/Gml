import { useRef, useState } from 'react'
import { Check, ChevronDown, X } from 'lucide-react'
import { inputKey, type SearchCatalog } from './algorithmSearch'
import type { Param } from './workflow.ts'
import './task-picker.css'

type Task = {
  id: string
  label: string
  example: string
  inputs: string
  parameters: string
  outputs: string
  metrics: string[]
}

export type TaskFamily = {
  id: string
  label: string
  description: string
  tasks: Task[]
  piece?: string
}

type Props = Param & { id: string; families: TaskFamily[]; value: string; save: (value: string) => void }

// 浏览任务和说明只修改弹窗内的选择。确认后才写入工作流。
function Catalog({ families, current, value, choose, close }: {
  families: TaskFamily[]
  current?: TaskFamily
  value: string
  choose: (id: string) => void
  close: () => void
}) {
  const [family, setFamily] = useState(current ?? families[0])
  const [preview, setPreview] = useState(value)
  const task = family.tasks.find(item => item.id === preview) ?? family.tasks[0]
  return <>
    <div className="task-heading">
      <strong>选择预测任务</strong>
      <button onClick={() => choose('auto')} title="根据表格中的目标列判断分类或回归">自动判断</button>
      <button onClick={close} aria-label="关闭任务面板"><X /></button>
    </div>
    <div className="task-body">
      <div className="task-list" role="group" aria-label="预测任务列表">
        {families.map(item => <button key={item.id} aria-pressed={family === item}
          onClick={() => { setFamily(item); setPreview(value) }}>
          {item.label}{!!item.tasks.length && <span aria-hidden="true" />}
        </button>)}
      </div>
      <div className="task-detail" key={family.id} aria-live="polite">
        <div className="task-heading">
          <strong>{family.label}</strong>
          {task ? <span><Check />可训练</span> :
            family.piece ? <span><Check />独立拼图</span> : <small>暂未支持</small>}
        </div>
        <p>{family.description}</p>
        {family.piece && <p>请从「添加拼图」中选择「{family.piece}」。</p>}
        {family.tasks.length > 1 && <div className="task-types" role="group" aria-label={family.label + '类型预览'}>
          {family.tasks.map(item => <button key={item.id} aria-pressed={task === item}
            onClick={() => setPreview(item.id)}>{item.label}</button>)}
        </div>}
        {task && <>
          <p>{task.example}</p>
          <dl>
            <dt>输入要求</dt><dd>{task.inputs}</dd>
            <dt>参数</dt><dd>{task.parameters}</dd>
            <dt>输出</dt><dd>{task.outputs}</dd>
            {!!task.metrics.length && <><dt>评估指标</dt><dd>{task.metrics.map(metric => <span key={metric}>{metric}</span>)}</dd></>}
          </dl>
          <button className="primary" onClick={() => choose(task.id)}>选用{family.label}</button>
        </>}
      </div>
    </div>
  </>
}

export function TaskPicker({ id, families, value, save, label, help, optionLabels }: Props) {
  const menu = useRef<HTMLDivElement>(null)
  const [open, setOpen] = useState(false)
  const current = families.find(family => family.tasks.some(task => task.id === value))
  function close() {
    menu.current?.hidePopover()
  }
  return <>
    <div className="field">
      <label htmlFor={id} title={help}>{label}</label>
      <button className="task-trigger" id={id} value={current?.id ?? value} popoverTarget={id + '-catalog'}
        aria-expanded={open} aria-haspopup="dialog">{current?.label ?? optionLabels?.[value] ?? value}<ChevronDown /></button>
      {!current && value !== 'auto' && <small role="alert">暂未支持此任务，请重新选择。</small>}
    </div>
    <div ref={menu} id={id + '-catalog'} className="task-menu" popover="auto" role="dialog" aria-label="选择预测任务"
      onToggle={e => setOpen(e.newState === 'open')} onKeyDown={e => e.stopPropagation()}>
      {open && <Catalog families={families} current={current} value={value} close={close} choose={task => {
        close()
        if (value !== task) save(task)
      }} />}
    </div>
    {current && current.tasks.length > 1 && <div className="field">
      <label htmlFor={id + '-type'}>{current.label}类型</label>
      <select id={id + '-type'} value={value} onChange={event => save(event.target.value)}>
        {current.tasks.map(task => <option key={task.id} value={task.id}>{task.label}</option>)}
      </select>
    </div>}
  </>
}

export function InputPicker({ id, label, help, task, modalities, catalog, save }: Param & {
  id: string
  task: string
  modalities: string[]
  catalog: SearchCatalog
  save: (value: string[]) => void
}) {
  const inputs = catalog.inputs.filter(item => Object.hasOwn(item.defaults, task))
  const value = inputKey({ modalities })
  const known = inputs.some(input => inputKey(input) === value)
  const target = task === 'regression' ? '数值列' : '类别列'
  return <div className="field">
    <label htmlFor={id} title={help}>{label}</label>
    <select id={id} value={value} disabled={known && inputs.length === 1} onChange={event => {
      const input = inputs.find(item => inputKey(item) === event.target.value)
      if (input) save(input.modalities)
    }}>
      {!known && <option value={value} disabled>{value}</option>}
      {inputs.map(input => <option key={inputKey(input)} value={inputKey(input)}>
        {input.modalities.map(key => catalog.modalities[key]).join(' + ')}
      </option>)}
    </select>
    {!known && <small role="alert">此任务不支持当前输入，请重新选择。</small>}
    {task === 'auto' && <small>根据目标列判断分类或回归。使用文本或图像时，请先选择预测任务。</small>}
    {task === 'forecasting' && <small>
      不选协变量时，只接历史表即可预测。选用后，请在「验证数据」或「预测新数据」中提供同名列的未来值。
      每条序列须紧接历史，长度不能超过预测步数。接入「处理特征」时读取原表。
    </small>}
    {value === 'text' && <small>目标列请选择{target}。训练只读取原表中的一列文本，预测时请提供同名文本列。</small>}
    {modalities.includes('image') && <small>
      从同一张表选择图片列{modalities.includes('text') && '、文本列'}和{target}。
      使用图片 ZIP 时，图片列选「图片」，{modalities.includes('text') && '在根目录添加 texts.csv，文本列选「文本」，'}
      目标列选{task === 'regression' ? '根目录下 labels.csv 中的「目标值」' : '「类别」'}。
    </small>}
  </div>
}

export function TaskMetrics({ families, task }: { families: TaskFamily[]; task: string }) {
  const metrics = families.flatMap(family => family.tasks).find(item => item.id === task)?.metrics
  return metrics?.length ? <div className="field task-metrics">
    <span>评估指标</span>
    <div>{metrics.map(metric => <span key={metric}>{metric}</span>)}</div>
  </div> : null
}
