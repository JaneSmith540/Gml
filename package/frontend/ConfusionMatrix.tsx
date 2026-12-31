import { useRef, useState } from 'react'
import { Download } from 'lucide-react'
import './confusion-matrix.css'

type Matrix = { labels: string[]; counts: number[][] }
export type MatrixData = Matrix | { classCount: number }

type Props = {
  data: MatrixData
  children: React.ReactNode
  folds: boolean
}

function shortLabel(value: string) {
  const chars = Array.from(value)
  return chars.length <= 8 ? value : chars.slice(0, 7).join('') + '…'
}

function saveImage(svg: SVGSVGElement) {
  const text = new XMLSerializer().serializeToString(svg)
  const url = URL.createObjectURL(new Blob([text], { type: 'image/svg+xml;charset=utf-8' }))
  const link = document.createElement('a')
  link.href = url
  link.download = '混淆矩阵.svg'
  link.click()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}

export function ConfusionMatrix({ data, children, folds }: Props) {
  const [ratio, setRatio] = useState(false)
  const image = useRef<SVGSVGElement>(null)
  if ('classCount' in data) return <>
    <p>共有 {data.classCount} 个类别，混淆矩阵最多展示 50 个类别。</p>
    {children}
  </>
  const { labels, counts } = data
  const totals = counts.map(row => row.reduce((a, b) => a + b, 0))
  const total = totals.reduce((a, b) => a + b, 0)
  const correct = counts.reduce((sum, row, i) => sum + row[i], 0)
  const max = Math.max(1, ...counts.flat())
  const n = labels.length
  const longer = labels.some(label => Array.from(label).length > 4)
  const cell = Math.max(longer ? 112 : n < 4 ? 104 : 76, String(max).length * 10 + 12)
  const left = longer ? 139 : 93
  const height = 47 + n * 35
  const width = left + n * cell + 5
  const unit = ratio ? '行占比' : '样本数'
  // 图形本身包含轴名、颜色和数字。单独保存后不依赖工作台的样式。
  return <div className="classification-report">
    <section className="confusion" aria-label="分类结果">
      <header>
        <h2>{folds ? '整体混淆矩阵' : '混淆矩阵'}</h2>
        <button aria-pressed={!ratio} onClick={() => setRatio(false)}>样本数</button>
        <button aria-pressed={ratio} title="每个格子占对应真实类别的比例" onClick={() => setRatio(true)}>行占比</button>
        <button aria-label="下载混淆矩阵" title="下载混淆矩阵 SVG 图片" onClick={() => image.current && saveImage(image.current)}>
          <Download />
        </button>
      </header>
      <div className="confusion-chart" tabIndex={0} aria-label="混淆矩阵图表">
        <svg ref={image} role="img" aria-label={`混淆矩阵，行是真实类别，列是预测类别，显示${unit}`}
          xmlns="http://www.w3.org/2000/svg" width={width} height={height} viewBox={`0 0 ${width} ${height}`}
          style={{ minWidth: left + n * (longer ? 102 : 56) }} data-compact={n <= 3}
          fontFamily="Segoe UI, Microsoft YaHei, sans-serif" fontSize="13" textAnchor="middle" fill="#d6c7b7">
          <title>混淆矩阵 · {unit} · {total} 个样本</title>
          <rect width={width} height={height} fill="#201c19" />
          <text x={left / 2} y="16" fill="#bcafa2">{unit}</text>
          <text x={left + n * cell / 2} y="16">预测类别</text>
          <text x="13" y={41 + n * 17.5} transform={`rotate(-90 13 ${41 + n * 17.5})`}>真实类别</text>
          {labels.map((label, i) => <g key={i}>
            <text x={left + (i + .5) * cell} y="35">{shortLabel(label)}<title>{label}</title></text>
            <text x={left - 10} y={63 + i * 35} textAnchor="end">{shortLabel(label)}<title>{label}</title></text>
          </g>)}
          {counts.map((row, i) => row.map((count, j) => {
            const share = totals[i] ? count / totals[i] : 0
            const opacity = count ? .26 + .74 * (ratio ? share : count / max) : 0
            const percentage = totals[i] ? (share * 100).toFixed(1) + '%' : '—'
            return <g key={i + '-' + j} transform={`translate(${left + j * cell} ${41 + i * 35})`}>
              <title>真实类别 {labels[i]}，预测类别 {labels[j]}，{count} 个样本，行占比 {percentage}</title>
              <rect width={cell - 3} height="32" rx="4" fill="#332e29" />
              <rect width={cell - 3} height="32" rx="4" fill={i === j ? '#f4b772' : '#91bddd'} opacity={opacity} />
              <text x={(cell - 3) / 2} y="21" fontSize="15" fontWeight={count ? 600 : 400}
                fill={opacity > .54 ? '#1c140c' : count ? '#fff4e7' : '#aa9e91'}>
                {ratio ? percentage : count}
              </text>
            </g>
          }))}
        </svg>
      </div>
    </section>
    <section className="matrix-stats" aria-label="整体指标">
      <header><span>{total} 个样本</span><span>正确 {correct}</span><span>错误 {total - correct}</span></header>
      {children}
    </section>
  </div>
}
