import { useRef, useState } from 'react'
import { ChartLine, Check, ChevronRight, Images, Shapes, Table2, X } from 'lucide-react'
import type { Param } from './workflow.ts'
import './task-picker.css'

type Task = {
  id: string
  label: string
  execution: string | null
  available: boolean
  piece?: string
  example: string
  inputs: string
  parameters: string
  outputs: string
  metrics: string[]
}

export type TaskScene = { id: string; label: string; tasks: Task[] }

const icons: Record<string, typeof Table2> = {
  tabular: Table2, time_series: ChartLine, multimodal: Images, extension: Shapes,
}

type Props = Param & { id: string; scenes: TaskScene[]; value: string; save: (value: string) => void }

// 浏览其他场景时只改面板内的选择。确认后才写入训练拼图。
function Catalog({ scenes, current, selected, choose, close }: {
  scenes: TaskScene[]
  current: TaskScene
  selected?: Task
  choose: (task: Task) => void
  close: () => void
}) {
  const [scene, setScene] = useState(current)
  const [task, setTask] = useState(selected ?? current.tasks[0])
  return <>
    <div className="task-heading">
      <strong>学习场景与任务</strong>
      <button onClick={close} aria-label="关闭任务面板"><X /></button>
    </div>
    <div className="task-scenes" role="group" aria-label="学习场景">
      {scenes.map(item => {
        const Icon = icons[item.id] ?? Shapes
        return <button key={item.id} aria-pressed={scene === item} onClick={() => {
          setScene(item)
          setTask(item === current && selected ? selected : item.tasks[0])
        }}><Icon />{item.label}</button>
      })}
    </div>
    <div className="task-body">
      <div className="task-list" role="group" aria-label={scene.label + '的任务'} key={scene.id}>
        {scene.tasks.map(item => <button key={item.id} aria-pressed={task === item}
          onClick={() => setTask(item)}>
          {item.label}{(item.available || item.piece) && <span aria-hidden="true" />}
        </button>)}
      </div>
      <div className="task-detail" key={scene.id + ':' + task.id} aria-live="polite">
        <div className="task-heading">
          <strong>{task.label}</strong>
          {task.piece ? <span><Check />独立拼图</span> :
            task.available ? <span><Check />可训练</span> : <small>暂未支持</small>}
        </div>
        <p>{task.example}</p>
        <dl>
          <dt>输入要求</dt><dd>{task.inputs}</dd>
          <dt>参数</dt><dd>{task.parameters}</dd>
          <dt>输出</dt><dd>{task.outputs}</dd>
          {!!task.metrics.length && <><dt>评估指标</dt><dd>{task.metrics.map(metric => <span key={metric}>{metric}</span>)}</dd></>}
        </dl>
        {task.available && <button className="primary" onClick={() => choose(task)}>选用{task.label}</button>}
      </div>
    </div>
  </>
}

export function TaskPicker({ id, scenes, value, save, label, help, options, optionLabels }: Props) {
  const menu = useRef<HTMLDivElement>(null)
  const [open, setOpen] = useState(false)
  // 旧的「分类」选项共用分类指标，不预选具体的类别数。
  const current = scenes.find(scene => scene.tasks.some(t => t.available && t.id === value)) ?? scenes[0]
  const selected = current.tasks.find(t => t.available && t.id === value)
  const metrics = (selected ?? current.tasks.find(t => t.available && t.execution === value))?.metrics
  const known = options?.includes(value)
  function close() {
    menu.current?.hidePopover()
  }
  return <>
    <div className="field">
      <label htmlFor={id + '-scene'}>学习场景</label>
      <button className="task-trigger" id={id + '-scene'} popoverTarget={id + '-catalog'}
        aria-expanded={open} aria-haspopup="dialog">{current.label}<ChevronRight /></button>
    </div>
    <div ref={menu} id={id + '-catalog'} className="task-menu" popover="auto" role="dialog" aria-label="学习场景与任务"
      onToggle={e => setOpen(e.newState === 'open')} onKeyDown={e => e.stopPropagation()}>
      {open && <Catalog scenes={scenes} current={current} selected={selected} close={close} choose={task => {
        close()
        if (value !== task.id) save(task.id)
      }} />}
    </div>
    <div className="field">
      <label htmlFor={id} title={help}>{label}</label>
      <select id={id} value={value} onChange={event => save(event.target.value)}>
        {!known && <option value={value} disabled>{value}</option>}
        {options?.map(key => <option key={key} value={key}>{optionLabels?.[key] ?? key}</option>)}
      </select>
      {value === 'forecasting' && <small>
        不选协变量时，只接历史表即可预测。选用后，请在「验证数据」或「预测新数据」中提供同名列的未来值。
        每条序列须紧接历史，长度不能超过预测步数。接入「处理特征」时读取原表。
      </small>}
      {(value === 'text_classification' || value === 'text_regression') && <small>
        目标列请选择{value === 'text_regression' ? '数值列' : '类别列'}。训练只读取原表中的一列文本，预测时请提供同名文本列。
      </small>}
      {value === 'image_classification' && <small>
        用「读取本地表格」打开图片 ZIP。将「图片列」设为「图片」，将「目标列」设为「类别」。
      </small>}
      {value === 'image_text_classification' && <small>
        从同一张表选择图片列、文本列和类别列。使用图片 ZIP 时，在根目录添加 texts.csv，三列分别选「图片」「文本」「类别」。
      </small>}
      {value === 'image_text_regression' && <small>
        选择图片列、文本列和数值目标列。使用图片 ZIP 时，将图片、texts.csv 和 labels.csv 放在根目录，三列分别选「图片」「文本」「目标值」。
      </small>}
      {value === 'image_regression' && <small>
        选择图片列和数值目标列。使用图片 ZIP 时，将「图片列」设为「图片」，将「目标列」设为 labels.csv 中的「目标值」。
      </small>}
      {!known && <small role="alert">暂未支持此任务，请重新选择。</small>}
    </div>
    {!!metrics?.length && <div className="field task-metrics">
      <span>评估指标</span>
      <div>{metrics.map(metric => <span key={metric}>{metric}</span>)}</div>
    </div>}
  </>
}
