import { useEffect, useRef } from 'react'
import * as echarts from 'echarts'
import { useChartData } from '../hooks/useChartData'

interface FeatureItem {
  name: string
  importance: number
}

export default function FeatureImportance() {
  const chartRef = useRef<HTMLDivElement>(null)
  const { data, loading } = useChartData<{ features: FeatureItem[] }>('/data/feature_importance')

  useEffect(() => {
    if (!chartRef.current || !data) return
    const chart = echarts.init(chartRef.current, 'dark')

    const sorted = [...data.features].sort((a, b) => a.importance - b.importance)

    chart.setOption({
      tooltip: {
        trigger: 'axis',
        axisPointer: { type: 'shadow' },
      },
      grid: { left: 160, right: 60, top: 10, bottom: 20 },
      xAxis: {
        type: 'value',
        name: '重要性权重',
        axisLabel: { formatter: '{value}%', color: '#b0b0b0' },
        axisLine: { lineStyle: { color: '#2a3a4a' } },
        splitLine: { lineStyle: { color: '#1e2d3d' } },
      },
      yAxis: {
        type: 'category',
        data: sorted.map((f) => f.name),
        axisLabel: { fontSize: 12, color: '#b0b0b0' },
        axisLine: { lineStyle: { color: '#2a3a4a' } },
        inverse: true,
      },
      series: [{
        type: 'bar',
        data: sorted.map((f) => ({
          value: parseFloat((f.importance * 100).toFixed(2)),
          itemStyle: {
            color: new echarts.graphic.LinearGradient(0, 0, 1, 0, [
              { offset: 0, color: '#0a3a4a' },
              { offset: 0.5, color: '#00e5ff' },
              { offset: 1, color: '#ffb74d' },
            ]),
            borderRadius: [0, 4, 4, 0],
          },
        })),
        barWidth: '55%',
        label: {
          show: true,
          position: 'right',
          formatter: '{c}%',
          color: '#ffb74d',
          fontSize: 12,
          fontWeight: 'bold',
        },
        emphasis: {
          itemStyle: {
            shadowBlur: 20,
            shadowColor: 'rgba(0, 229, 255, 0.6)',
          },
        },
      }],
    } as echarts.EChartsOption)

    const handleResize = () => chart.resize()
    window.addEventListener('resize', handleResize)
    return () => {
      window.removeEventListener('resize', handleResize)
      chart.dispose()
    }
  }, [data])

  return (
    <section className="animate-slide-up">
      <h2 className="text-2xl font-display font-bold text-tech-cyan mb-6 tracking-wider glow-text">
        ◆ XGBoost 特征重要性排名
      </h2>
      <div className="glass-card">
        <div ref={chartRef} className="chart-container" style={{ minHeight: 420 }} />
      </div>
      <p className="text-xs text-gray-500 mt-3 font-body">
        RAM容量和硬盘容量是价格预测最重要的两个特征，其次是CPU和GPU性能等级——与业务直觉高度一致
      </p>
    </section>
  )
}