import { useEffect, useRef } from 'react'
import * as echarts from 'echarts'
import { useChartData } from '../hooks/useChartData'

interface ModelMetric {
  name: string
  mae: number
  rmse: number
  r2: number
}

interface CVResult {
  name: string
  mae_mean: number
  mae_std: number
  r2_mean: number
  r2_std: number
}

export default function ModelMetrics() {
  return (
    <section id="metrics" className="animate-slide-up">
      <h2 className="text-2xl font-display font-bold text-tech-cyan mb-6 tracking-wider glow-text">
        ◆ 模型性能评估
      </h2>
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <MetricsBarChart />
        <CrossValidationTable />
      </div>
    </section>
  )
}

function MetricsBarChart() {
  const chartRef = useRef<HTMLDivElement>(null)
  const { data, loading } = useChartData<{ models: ModelMetric[] }>('/data/metrics')

  useEffect(() => {
    if (!chartRef.current || !data) return
    const chart = echarts.init(chartRef.current, 'dark')

    chart.setOption({
      tooltip: { trigger: 'axis' },
      legend: {
        data: ['R² 决定系数', 'RMSE', 'MAE'],
        textStyle: { color: '#b0b0b0' },
        top: 0,
      },
      grid: { left: 60, right: 40, top: 50, bottom: 40 },
      xAxis: {
        type: 'category',
        data: data.models.map((m) => m.name),
        axisLabel: { color: '#b0b0b0', fontSize: 11 },
        axisLine: { lineStyle: { color: '#2a3a4a' } },
      },
      yAxis: [
        {
          type: 'value',
          name: 'R²',
          max: 1,
          axisLabel: { color: '#b0b0b0' },
          splitLine: { lineStyle: { color: '#1e2d3d' } },
        },
        {
          type: 'value',
          name: '误差 (EUR)',
          axisLabel: { color: '#b0b0b0' },
          splitLine: { show: false },
        },
      ],
      series: [
        {
          name: 'R² 决定系数',
          type: 'bar',
          data: data.models.map((m) => parseFloat(m.r2.toFixed(4))),
          itemStyle: {
            color: new echarts.graphic.LinearGradient(0, 0, 0, 1, [
              { offset: 0, color: '#00e5ff' },
              { offset: 1, color: '#0088aa' },
            ]),
            borderRadius: [4, 4, 0, 0],
          },
          barWidth: '25%',
          label: { show: true, position: 'top', color: '#00e5ff', fontSize: 11, formatter: '{c}' },
        },
        {
          name: 'RMSE',
          type: 'bar',
          yAxisIndex: 1,
          data: data.models.map((m) => parseFloat(m.rmse.toFixed(1))),
          itemStyle: {
            color: new echarts.graphic.LinearGradient(0, 0, 0, 1, [
              { offset: 0, color: '#ffb74d' },
              { offset: 1, color: '#cc8800' },
            ]),
            borderRadius: [4, 4, 0, 0],
          },
          barWidth: '25%',
          label: { show: true, position: 'top', color: '#ffb74d', fontSize: 11, formatter: '{c}' },
        },
        {
          name: 'MAE',
          type: 'bar',
          yAxisIndex: 1,
          data: data.models.map((m) => parseFloat(m.mae.toFixed(1))),
          itemStyle: {
            color: new echarts.graphic.LinearGradient(0, 0, 0, 1, [
              { offset: 0, color: '#b388ff' },
              { offset: 1, color: '#7744cc' },
            ]),
            borderRadius: [4, 4, 0, 0],
          },
          barWidth: '25%',
          label: { show: true, position: 'top', color: '#b388ff', fontSize: 11, formatter: '{c}' },
        },
      ],
    } as echarts.EChartsOption)

    const handleResize = () => chart.resize()
    window.addEventListener('resize', handleResize)
    return () => {
      window.removeEventListener('resize', handleResize)
      chart.dispose()
    }
  }, [data])

  return (
    <div className="glass-card">
      <h3 className="section-title">三模型指标对比</h3>
      <div ref={chartRef} className="chart-container" />
    </div>
  )
}

function CrossValidationTable() {
  const { data, loading } = useChartData<{ models: CVResult[] }>('/data/cross_validation')

  if (loading || !data) {
    return (
      <div className="glass-card">
        <h3 className="section-title">5折交叉验证</h3>
        <div className="animate-pulse h-64 bg-tech-bg rounded-lg" />
      </div>
    )
  }

  return (
    <div className="glass-card">
      <h3 className="section-title">5折交叉验证结果</h3>
      <div className="overflow-x-auto">
        <table className="w-full text-sm font-body">
          <thead>
            <tr className="border-b border-tech-border">
              <th className="text-left py-3 px-3 text-tech-cyan font-display text-xs tracking-wider">模型</th>
              <th className="text-center py-3 px-3 text-tech-cyan font-display text-xs tracking-wider">MAE (mean ± std)</th>
              <th className="text-center py-3 px-3 text-tech-cyan font-display text-xs tracking-wider">R² (mean ± std)</th>
            </tr>
          </thead>
          <tbody>
            {data.models.map((m, i) => (
              <tr key={i} className="border-b border-tech-border hover:bg-tech-bg transition-colors">
                <td className="py-3 px-3 font-medium">{m.name}</td>
                <td className="text-center py-3 px-3 font-mono text-tech-gold">
                  {m.mae_mean.toFixed(2)} ± {m.mae_std.toFixed(2)}
                </td>
                <td className="text-center py-3 px-3 font-mono text-tech-green">
                  {m.r2_mean.toFixed(4)} ± {m.r2_std.toFixed(4)}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="text-xs text-gray-600 mt-4 font-body">
        XGBoost 表现最优，MAE 仅 119.58 ± 12.00，R² 达到 0.8200 ± 0.0242
      </p>
    </div>
  )
}