import { useEffect, useRef } from 'react'
import * as echarts from 'echarts'
import { useChartData } from '../hooks/useChartData'

const darkTheme = {
  textStyle: { color: '#b0b0b0' },
  axisLine: { lineStyle: { color: '#2a3a4a' } },
  splitLine: { lineStyle: { color: '#1e2d3d' } },
}

function useECharts<T>(
  endpoint: string,
  getOption: (data: T) => echarts.EChartsOption
) {
  const chartRef = useRef<HTMLDivElement>(null)
  const { data } = useChartData<T>(endpoint)

  useEffect(() => {
    if (!chartRef.current || !data) return
    const chart = echarts.init(chartRef.current, 'dark')
    chart.setOption(getOption(data) as echarts.EChartsOption)
    const handleResize = () => chart.resize()
    window.addEventListener('resize', handleResize)
    return () => {
      window.removeEventListener('resize', handleResize)
      chart.dispose()
    }
  }, [data, getOption])

  return { chartRef }
}

function PriceHistogram() {
  const { chartRef } = useECharts<{ prices: number[] }>(
    '/data/charts/price_distribution',
    (data) => {
      const prices = data.prices
      const bins = 30
      const min = Math.min(...prices)
      const max = Math.max(...prices)
      const binWidth = (max - min) / bins
      const histogram = Array(bins).fill(0)
      prices.forEach((p) => {
        const idx = Math.min(Math.floor((p - min) / binWidth), bins - 1)
        histogram[idx]++
      })
      const categories = Array.from({ length: bins }, (_, i) =>
        (min + i * binWidth).toFixed(0)
      )

      return {
        ...darkTheme,
        tooltip: { trigger: 'axis' },
        xAxis: {
          type: 'category',
          data: categories,
          name: '价格 (EUR)',
          axisLabel: { rotate: 45, fontSize: 10 },
        },
        yAxis: { type: 'value', name: '频数' },
        series: [{
          type: 'bar',
          data: histogram,
          color: '#00e5ff',
          barWidth: '90%',
        } as echarts.EChartsOption['series'] extends (infer U)[] ? U : never],
      } as echarts.EChartsOption
    }
  )

  return (
    <div className="glass-card">
      <h3 className="section-title">价格分布直方图</h3>
      <div ref={chartRef} className="chart-container" />
    </div>
  )
}

function BrandBoxplot() {
  const { chartRef } = useECharts<{ brands: { brand: string; prices: number[] }[] }>(
    '/data/charts/brand_boxplot',
    (data) => ({
      ...darkTheme,
      tooltip: { trigger: 'item' },
      grid: { left: 100, right: 20, bottom: 60, top: 20 },
      xAxis: {
        type: 'category',
        data: data.brands.map((b) => b.brand),
        axisLabel: { rotate: 45, fontSize: 10, interval: 0 },
      },
      yAxis: { type: 'value', name: '价格 (EUR)' },
      series: [{
        type: 'boxplot',
        data: data.brands.map((b) => {
          const sorted = [...b.prices].sort((a, b) => a - b)
          const q1 = sorted[Math.floor(sorted.length * 0.25)]
          const q3 = sorted[Math.floor(sorted.length * 0.75)]
          const median = sorted[Math.floor(sorted.length * 0.5)]
          const min = sorted[0]
          const max = sorted[sorted.length - 1]
          return [min, q1, median, q3, max]
        }),
        itemStyle: { color: '#00e5ff', borderColor: '#ffb74d' },
      }],
    } as echarts.EChartsOption)
  )

  return (
    <div className="glass-card">
      <h3 className="section-title">各品牌价格分布箱线图</h3>
      <div ref={chartRef} className="chart-container" />
    </div>
  )
}

function CorrelationHeatmap() {
  const { chartRef } = useECharts<{ labels: string[]; matrix: number[][] }>(
    '/data/charts/correlation',
    (data) => ({
      ...darkTheme,
      tooltip: { trigger: 'item' },
      grid: { left: 120, right: 20, bottom: 60, top: 20 },
      xAxis: {
        type: 'category',
        data: data.labels,
        axisLabel: { rotate: 30, fontSize: 10 },
        position: 'top',
      },
      yAxis: {
        type: 'category',
        data: data.labels,
        axisLabel: { fontSize: 10 },
      },
      visualMap: {
        min: -1,
        max: 1,
        inRange: { color: ['#0f1923', '#1a3a4a', '#00e5ff', '#ffb74d'] },
        textStyle: { color: '#fff' },
        orient: 'horizontal',
        left: 'center',
        bottom: 0,
      },
      series: [{
        type: 'heatmap',
        data: data.matrix.flatMap((row, i) =>
          row.map((v, j) => [j, i, parseFloat(v.toFixed(3))])
        ),
        label: {
          show: true,
          formatter: (p: Record<string, unknown>) => {
            const val = (p as { value: number[] }).value
            return val ? val[2].toFixed(2) : ''
          },
          fontSize: 9,
          color: '#e0e0e0',
        },
        emphasis: {
          itemStyle: { shadowBlur: 10, shadowColor: 'rgba(0, 229, 255, 0.5)' },
        },
      }],
    } as echarts.EChartsOption)
  )

  return (
    <div className="glass-card">
      <h3 className="section-title">核心配置-价格相关性热力图</h3>
      <div ref={chartRef} className="chart-container" />
    </div>
  )
}

function RamScatter() {
  const { chartRef } = useECharts<{ data: number[][] }>(
    '/data/charts/ram_scatter',
    (data) => ({
      ...darkTheme,
      tooltip: {
        trigger: 'item',
        formatter: (params: unknown) => {
          const p = params as { value: [number, number] }
          return `RAM: ${p.value[0]}GB<br/>Price: €${p.value[1].toFixed(2)}`
        },
      },
      xAxis: { type: 'value', name: '内存 (GB)' },
      yAxis: { type: 'value', name: '价格 (USD)' },
      series: [{
        type: 'scatter',
        data: data.data,
        symbolSize: 6,
        itemStyle: { color: '#ffb74d', opacity: 0.7 },
      }],
    } as echarts.EChartsOption)
  )

  return (
    <div className="glass-card">
      <h3 className="section-title">内存容量 vs 价格散点图</h3>
      <div ref={chartRef} className="chart-container" />
    </div>
  )
}

export default function EDACharts() {
  return (
    <section id="eda" className="animate-slide-up">
      <h2 className="text-2xl font-display font-bold text-tech-cyan mb-6 tracking-wider glow-text">
        ◆ EDA 数据探索分析
      </h2>
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <PriceHistogram />
        <BrandBoxplot />
        <CorrelationHeatmap />
        <RamScatter />
      </div>
    </section>
  )
}