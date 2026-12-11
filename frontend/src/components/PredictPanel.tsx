import { useState, useEffect } from 'react'
import { useChartData } from '../hooks/useChartData'
import { Cpu, Monitor, Zap, HardDrive } from 'lucide-react'

interface FeatureOptions {
  cpu_options: { value: number; label: string }[]
  gpu_options: { value: number; label: string }[]
  brand_options: string[]
  os_options: string[]
}

export default function PredictPanel() {
  const { data: options } = useChartData<FeatureOptions>('/data/feature_options')

  const [cpuRank, setCpuRank] = useState(2)
  const [gpuRank, setGpuRank] = useState(2)
  const [ramGb, setRamGb] = useState(16)
  const [storageGb, setStorageGb] = useState(512)
  const [screenSize, setScreenSize] = useState(15.6)
  const [weightKg, setWeightKg] = useState(1.8)
  const [brand, setBrand] = useState('Dell')
  const [os, setOs] = useState('Windows 10')

  const [predictedPrice, setPredictedPrice] = useState<number | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const handlePredict = async () => {
    setLoading(true)
    setError(null)
    try {
      const res = await fetch('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          cpu_rank: cpuRank,
          gpu_rank: gpuRank,
          ram_gb: ramGb,
          storage_gb: storageGb,
          screen_size: screenSize,
          weight_kg: weightKg,
          brand,
          os,
        }),
      })
      const result = await res.json()
      if (result.success) {
        setPredictedPrice(result.predicted_price)
      } else {
        setError(result.error || '预测失败')
      }
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : '网络错误')
    } finally {
      setLoading(false)
    }
  }

  return (
    <section id="predict" className="animate-slide-up">
      <h2 className="text-2xl font-display font-bold text-tech-cyan mb-6 tracking-wider glow-text">
        ◆ 在线价格预测
      </h2>
      <div className="glass-card">
        <div className="grid grid-cols-1 lg:grid-cols-5 gap-6">
          {/* 左侧表单 */}
          <div className="lg:col-span-3 grid grid-cols-1 md:grid-cols-2 gap-5">
            {/* CPU等级 */}
            <div className="space-y-2">
              <label className="flex items-center gap-2 text-sm font-body text-gray-400">
                <Cpu className="w-4 h-4 text-tech-cyan" /> CPU 等级
              </label>
              <select
                value={cpuRank}
                onChange={(e) => setCpuRank(Number(e.target.value))}
                className="w-full bg-tech-bg border border-tech-border rounded-lg px-3 py-2.5 text-sm text-white
                           focus:border-tech-cyan focus:outline-none transition-colors font-body"
              >
                {options?.cpu_options.map((o) => (
                  <option key={o.value} value={o.value}>{o.label}</option>
                ))}
              </select>
            </div>

            {/* GPU等级 */}
            <div className="space-y-2">
              <label className="flex items-center gap-2 text-sm font-body text-gray-400">
                <Monitor className="w-4 h-4 text-tech-gold" /> GPU 等级
              </label>
              <select
                value={gpuRank}
                onChange={(e) => setGpuRank(Number(e.target.value))}
                className="w-full bg-tech-bg border border-tech-border rounded-lg px-3 py-2.5 text-sm text-white
                           focus:border-tech-cyan focus:outline-none transition-colors font-body"
              >
                {options?.gpu_options.map((o) => (
                  <option key={o.value} value={o.value}>{o.label}</option>
                ))}
              </select>
            </div>

            {/* 内存 RAM */}
            <div className="space-y-2">
              <label className="flex items-center gap-2 text-sm font-body text-gray-400">
                <Zap className="w-4 h-4 text-tech-purple" /> 内存 (GB)
              </label>
              <div className="flex items-center gap-3">
                <input
                  type="range"
                  min={4}
                  max={128}
                  step={4}
                  value={ramGb}
                  onChange={(e) => setRamGb(Number(e.target.value))}
                  className="flex-1 accent-tech-cyan"
                />
                <span className="w-14 text-center font-mono text-tech-cyan text-sm font-bold">
                  {ramGb}GB
                </span>
              </div>
            </div>

            {/* 硬盘 */}
            <div className="space-y-2">
              <label className="flex items-center gap-2 text-sm font-body text-gray-400">
                <HardDrive className="w-4 h-4 text-tech-gold" /> 硬盘 (GB)
              </label>
              <div className="flex items-center gap-3">
                <input
                  type="range"
                  min={32}
                  max={4096}
                  step={32}
                  value={storageGb}
                  onChange={(e) => setStorageGb(Number(e.target.value))}
                  className="flex-1 accent-tech-gold"
                />
                <span className="w-16 text-center font-mono text-tech-gold text-sm font-bold">
                  {storageGb}GB
                </span>
              </div>
            </div>

            {/* 屏幕尺寸 */}
            <div className="space-y-2">
              <label className="flex items-center gap-2 text-sm font-body text-gray-400">
                <Monitor className="w-4 h-4 text-tech-green" /> 屏幕尺寸 (英寸)
              </label>
              <div className="flex items-center gap-3">
                <input
                  type="range"
                  min={10}
                  max={18}
                  step={0.1}
                  value={screenSize}
                  onChange={(e) => setScreenSize(Number(e.target.value))}
                  className="flex-1 accent-tech-green"
                />
                <span className="w-14 text-center font-mono text-tech-green text-sm font-bold">
                  {screenSize.toFixed(1)}"
                </span>
              </div>
            </div>

            {/* 重量 */}
            <div className="space-y-2">
              <label className="flex items-center gap-2 text-sm font-body text-gray-400">
                <HardDrive className="w-4 h-4 text-tech-purple" /> 重量 (kg)
              </label>
              <div className="flex items-center gap-3">
                <input
                  type="range"
                  min={0.5}
                  max={5}
                  step={0.1}
                  value={weightKg}
                  onChange={(e) => setWeightKg(Number(e.target.value))}
                  className="flex-1 accent-tech-purple"
                />
                <span className="w-14 text-center font-mono text-tech-purple text-sm font-bold">
                  {weightKg.toFixed(1)}kg
                </span>
              </div>
            </div>

            {/* 品牌 */}
            <div className="space-y-2">
              <label className="flex items-center gap-2 text-sm font-body text-gray-400">
                <Zap className="w-4 h-4 text-tech-cyan" /> 品牌
              </label>
              <select
                value={brand}
                onChange={(e) => setBrand(e.target.value)}
                className="w-full bg-tech-bg border border-tech-border rounded-lg px-3 py-2.5 text-sm text-white
                           focus:border-tech-cyan focus:outline-none transition-colors font-body"
              >
                {options?.brand_options.map((b) => (
                  <option key={b} value={b}>{b}</option>
                ))}
              </select>
            </div>

            {/* 操作系统 */}
            <div className="space-y-2">
              <label className="flex items-center gap-2 text-sm font-body text-gray-400">
                <Cpu className="w-4 h-4 text-tech-gold" /> 操作系统
              </label>
              <select
                value={os}
                onChange={(e) => setOs(e.target.value)}
                className="w-full bg-tech-bg border border-tech-border rounded-lg px-3 py-2.5 text-sm text-white
                           focus:border-tech-cyan focus:outline-none transition-colors font-body"
              >
                {options?.os_options.map((o) => (
                  <option key={o} value={o}>{o}</option>
                ))}
              </select>
            </div>
          </div>

          {/* 右侧预测结果 */}
          <div className="lg:col-span-2 flex flex-col items-center justify-center gap-4 p-6
                          bg-tech-bg bg-opacity-50 rounded-xl border border-tech-border">
            <button
              onClick={handlePredict}
              disabled={loading}
              className="btn-primary w-full text-center"
            >
              {loading ? '预测中...' : '预测价格'}
            </button>

            {error && (
              <div className="text-tech-red text-sm font-body text-center">{error}</div>
            )}

            {predictedPrice !== null && !error && (
              <div className="text-center animate-count-up">
                <p className="text-sm text-gray-500 font-body mb-2">预估售价</p>
                <p className="text-5xl font-display font-bold text-tech-cyan glow-text">
                  €{predictedPrice.toFixed(2)}
                </p>
                <p className="text-xs text-gray-600 mt-2 font-body">
                  基于 XGBoost 回归模型 (R²=0.8522)
                </p>
              </div>
            )}

            {predictedPrice === null && !error && !loading && (
              <div className="text-center py-8">
                <p className="text-gray-600 font-body text-sm">
                  选择左侧笔记本配置参数，<br />点击预测按钮获取预估价格
                </p>
              </div>
            )}
          </div>
        </div>
      </div>
    </section>
  )
}