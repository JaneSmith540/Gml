import { useId, useLayoutEffect, useRef, useState } from 'react'
import './training-curve.css'

type Point = { step: number; loss: number; validationLoss?: number }
export type CurveData = { unit: 'epoch' | 'iteration'; total: number; points: Point[] }

const format = (n: number, precision = 5) => String(Number(n.toPrecision(precision)))

// 刻度采用实际迭代轮次。长曲线抽取的点间距可能不相等。
function steps(total: number, width: number) {
  if (total === 1) return [1]
  const spacing = Math.max(1, Math.ceil(total / Math.max(2, Math.min(10, Math.floor(width / 72)))))
  const base = 10 ** Math.floor(Math.log10(spacing))
  const interval = [1, 2, 5, 10].find(factor => factor * base >= spacing)! * base
  const ticks = [1]
  for (let n = interval; n < total; n += interval) {
    if (n - 1 >= spacing * .55 && total - n >= spacing * .55) ticks.push(n)
  }
  return [...ticks, total]
}

export function TrainingCurve({ data: { points, unit, total } }: { data: CurveData }) {
  const chart = useRef<SVGSVGElement>(null)
  const fill = useId()
  const [size, resize] = useState({ width: 650, height: 150 })
  const [index, select] = useState(points.length - 1)
  const active = points[index]
  const axis = unit === 'epoch' ? 'Epoch' : '迭代轮次'
  const hasValidation = active.validationLoss !== undefined
  useLayoutEffect(() => {
    const observer = new ResizeObserver(([entry]) => {
      const { width, height } = entry.contentRect
      if (width && height) resize({ width, height })
    })
    observer.observe(chart.current!)
    return () => observer.disconnect()
  }, [])

  const values = points.flatMap(p => p.validationLoss === undefined ? [p.loss] : [p.loss, p.validationLoss])
  const min = Math.min(...values)
  const max = Math.max(...values)
  const lower = min === max ? min - Math.abs(min) * .1 : min
  const upper = min === max ? max + (Math.abs(max) || 1) * .1 : max
  const lines = Math.max(2, Math.min(5, Math.floor((size.height - 36) / 29)))
  const ticks = Array.from({ length: lines + 1 }, (_, i) => lower + (upper - lower) * i / lines)
  const precision = Math.min(9, Math.max(3, Math.ceil(Math.log10(Math.max(Math.abs(lower), Math.abs(upper)) / (upper - lower))) + 2))
  const left = Math.max(46, ...ticks.map(v => format(v, precision).length * 7 + 14))
  const right = Math.max(left + 50, size.width - 24)
  const top = 12, bottom = size.height - 25
  const x = (step: number) => total === 1 ? (right + left) / 2 : left + (right - left) * (step - 1) / (total - 1)
  const y = (value: number) => bottom - (bottom - top) * (value - lower) / (upper - lower)
  const line = (key: 'loss' | 'validationLoss') => points.map(p => x(p.step) + ',' + y(p[key]!)).join(' ')
  const train = line('loss')
  function inspect(clientX: number) {
    const position = clientX - chart.current!.getBoundingClientRect().left
    let closest = 0
    for (let i = 1; i < points.length; i++) {
      if (Math.abs(x(points[i].step) - position) < Math.abs(x(points[closest].step) - position)) closest = i
    }
    select(closest)
  }

  return <section className="training-curve" aria-label="训练过程">
    <header>
      <span>{axis} · 第 {active.step} 轮 / 共 {total} 轮</span>
      <span className="training-value">训练损失 <b>{format(active.loss)}</b></span>
      {hasValidation && <span className="validation-value">内部验证损失 <b>{format(active.validationLoss!)}</b></span>}
      {points.length < total && <span>展示 {points.length} 个采样点</span>}
    </header>
    <svg role="img" aria-label={`训练损失随 ${axis} 变化，第 ${active.step} 轮，损失 ${format(active.loss)}`}
      ref={chart} tabIndex={0} onPointerMove={event => inspect(event.clientX)}
      onPointerDown={event => inspect(event.clientX)}
      onKeyDown={event => {
        if (event.key === 'Home') select(0)
        else if (event.key === 'End') select(points.length - 1)
        else if (event.key === 'ArrowLeft') select(Math.max(0, index - 1))
        else if (event.key === 'ArrowRight') select(Math.min(points.length - 1, index + 1))
        else return
        event.preventDefault()
      }}>
      <title>横轴为{axis}，纵轴为损失值。移动指针或按左右方向键查看各轮记录。</title>
      <defs>
        <linearGradient id={fill} x1="0" y1="0" x2="0" y2="1">
          <stop stopColor="var(--accent)" stopOpacity=".21" />
          <stop offset="1" stopColor="var(--accent)" stopOpacity=".02" />
        </linearGradient>
      </defs>
      {ticks.map((value, i) => <g key={i}>
        <line x1={left} y1={y(value)} x2={right} y2={y(value)} stroke="var(--line)" strokeDasharray={i ? '3 4' : undefined} />
        <text x={left - 9} y={y(value) + 4} textAnchor="end">{format(value, precision)}</text>
      </g>)}
      {steps(total, right - left).map(step =>
        <text key={step} x={x(step)} y={bottom + 18} textAnchor="middle">{step}</text>)}
      {points.length > 1 && <>
        <polygon points={`${left},${bottom} ${train} ${right},${bottom}`} fill={`url(#${fill})`} />
        <polyline points={train} fill="none" stroke="var(--accent)" strokeWidth="2" strokeLinejoin="round" />
        {hasValidation && <polyline points={line('validationLoss')} fill="none" stroke="var(--validation)"
          strokeWidth="2" strokeDasharray="5 3" strokeLinejoin="round" />}
      </>}
      <line x1={x(active.step)} x2={x(active.step)} y1={top} y2={bottom} stroke="var(--muted)" strokeDasharray="3 3" />
      <circle cx={x(active.step)} cy={y(active.loss)} r="4" fill="var(--accent)" stroke="var(--base)" />
      {hasValidation && <circle cx={x(active.step)} cy={y(active.validationLoss!)} r="4" fill="var(--validation)" stroke="var(--base)" />}
    </svg>
  </section>
}
