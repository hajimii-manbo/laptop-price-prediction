import { useChartData } from '../hooks/useChartData'
import { Database, Cpu, DollarSign, TrendingUp } from 'lucide-react'

interface OverviewData {
  total_samples: number
  total_features: number
  best_model_r2: number
  price_range: string
  price_min: number
  price_max: number
  price_mean: number
}

export default function StatsCards() {
  const { data, loading } = useChartData<OverviewData>('/data/overview')

  if (loading || !data) {
    return (
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        {[...Array(4)].map((_, i) => (
          <div key={i} className="glass-card animate-pulse h-28" />
        ))}
      </div>
    )
  }

  const cards = [
    {
      icon: <Database className="w-6 h-6" />,
      label: '样本总量',
      value: data.total_samples.toLocaleString(),
      sub: `特征维度: ${data.total_features}`,
      color: 'text-tech-cyan',
    },
    {
      icon: <DollarSign className="w-6 h-6" />,
      label: '价格范围',
      value: `€${data.price_min} - €${data.price_max}`,
      sub: `均价: €${data.price_mean.toFixed(0)}`,
      color: 'text-tech-gold',
    },
    {
      icon: <TrendingUp className="w-6 h-6" />,
      label: '最优模型 R²',
      value: data.best_model_r2.toFixed(4),
      sub: 'XGBoost 回归',
      color: 'text-tech-green',
    },
    {
      icon: <Cpu className="w-6 h-6" />,
      label: '训练/测试集',
      value: '1042 / 261',
      sub: '80% / 20% 划分',
      color: 'text-tech-purple',
    },
  ]

  return (
    <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
      {cards.map((card, i) => (
        <div
          key={i}
          className="glass-card animate-fade-in"
          style={{ animationDelay: `${i * 0.1}s` }}
        >
          <div className={`${card.color} mb-3`}>{card.icon}</div>
          <p className="text-xs text-gray-500 font-body mb-1">{card.label}</p>
          <p className="stat-value text-xl lg:text-2xl">{card.value}</p>
          <p className="text-xs text-gray-600 mt-1 font-body">{card.sub}</p>
        </div>
      ))}
    </div>
  )
}