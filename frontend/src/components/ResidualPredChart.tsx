import { useEffect, useRef } from 'react'
import * as echarts from 'echarts'
import { useChartData } from '../hooks/useChartData'

export default function ResidualPredChart() {
  return (
    <section className="animate-slide-up">
      <h2 className="text-2xl font-display font-bold text-tech-cyan mb-6 tracking-wider glow-text">
        ◆ 预测效果分析
      </h2>
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <TrueVsPred />
        <ResidualDist />
      </div>
    </section>
  )
}

function TrueVsPred() {
  const chartRef = useRef<HTMLDivElement>(null)
  const { data } = useChartData<{ points: number[][]; min_price: number; max_price: number }>(
    '/data/charts/true_vs_pred'
  )

  useEffect(() => {
    if (!chartRef.current || !data) return
    const chart = echarts.init(chartRef.current, 'dark')

    // 从实际数据点计算坐标轴范围，包含真实值和预测值
    let allMin = Infinity
    let allMax = -Infinity
    data.points.forEach(([trueVal, predVal]) => {
      allMin = Math.min(allMin, trueVal, predVal)
      allMax = Math.max(allMax, trueVal, predVal)
    })
    // 留 5% 边距
    const padding = (allMax - allMin) * 0.05
    const axisMin = allMin - padding
    const axisMax = allMax + padding

    chart.setOption({
      tooltip: {
        trigger: 'item',
        formatter: (params: unknown) => {
          const p = params as { value: [number, number] }
          return `真实: €${p.value[0].toFixed(2)}<br/>预测: €${p.value[1].toFixed(2)}`
        },
      },
      xAxis: {
        type: 'value',
        name: '真实价格 (EUR)',
        min: axisMin,
        max: axisMax,
        axisLine: { lineStyle: { color: '#2a3a4a' } },
        splitLine: { lineStyle: { color: '#1e2d3d' } },
        axisLabel: { color: '#b0b0b0', formatter: (v: number) => Math.round(v).toString() },
      },
      yAxis: {
        type: 'value',
        name: '预测价格 (EUR)',
        min: axisMin,
        max: axisMax,
        axisLine: { lineStyle: { color: '#2a3a4a' } },
        splitLine: { lineStyle: { color: '#1e2d3d' } },
        axisLabel: { color: '#b0b0b0', formatter: (v: number) => Math.round(v).toString() },
      },
      series: [
        {
          type: 'scatter',
          data: data.points,
          symbolSize: 6,
          itemStyle: { color: '#00e5ff', opacity: 0.6 },
        },
        {
          type: 'line',
          data: [
            [axisMin, axisMin],
            [axisMax, axisMax],
          ],
          lineStyle: { color: '#ffb74d', type: 'dashed', width: 2 },
          symbol: 'none',
          name: 'Perfect Prediction',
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
      <h3 className="section-title">XGBoost: 真实值 vs 预测值</h3>
      <div ref={chartRef} className="chart-container" />
    </div>
  )
}

function ResidualDist() {
  const chartRef = useRef<HTMLDivElement>(null)
  const { data } = useChartData<{ residuals: number[] }>('/data/charts/residuals')

  useEffect(() => {
    if (!chartRef.current || !data) return
    const chart = echarts.init(chartRef.current, 'dark')

    // 手动分箱计算直方图
    const residuals = data.residuals
    const bins = 25
    const rMin = Math.min(...residuals)
    const rMax = Math.max(...residuals)
    const binWidth = (rMax - rMin) / bins
    const histogram = Array(bins).fill(0)
    residuals.forEach((r) => {
      const idx = Math.min(Math.floor((r - rMin) / binWidth), bins - 1)
      histogram[idx]++
    })
    const categories = Array.from({ length: bins }, (_, i) =>
      (rMin + i * binWidth + binWidth / 2).toFixed(1)
    )

    chart.setOption({
      tooltip: {
        trigger: 'axis',
        axisPointer: { type: 'shadow' },
      },
      xAxis: {
        type: 'category',
        data: categories,
        name: '残差 (真实 - 预测)',
        axisLabel: { rotate: 45, fontSize: 9, color: '#b0b0b0', interval: 3 },
        axisLine: { lineStyle: { color: '#2a3a4a' } },
        splitLine: { show: false },
      },
      yAxis: {
        type: 'value',
        name: '频数',
        minInterval: 1,
        axisLine: { lineStyle: { color: '#2a3a4a' } },
        splitLine: { lineStyle: { color: '#1e2d3d' } },
        axisLabel: { color: '#b0b0b0' },
      },
      series: [{
        type: 'bar',
        data: histogram,
        barWidth: '95%',
        itemStyle: {
          color: new echarts.graphic.LinearGradient(0, 0, 0, 1, [
            { offset: 0, color: '#b388ff' },
            { offset: 1, color: '#5c3d8f' },
          ]),
          borderRadius: [3, 3, 0, 0],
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
    <div className="glass-card">
      <h3 className="section-title">预测残差分布</h3>
      <div ref={chartRef} className="chart-container" />
      <p className="text-xs text-gray-500 mt-2 font-body">
        残差呈近似正态分布，中心在0附近，表明模型预测无明显系统性偏差
      </p>
    </div>
  )
}