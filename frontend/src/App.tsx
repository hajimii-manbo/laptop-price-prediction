import Navbar from './components/Navbar'
import StatsCards from './components/StatsCards'
import EDACharts from './components/EDACharts'
import ModelMetrics from './components/ModelMetrics'
import ResidualPredChart from './components/ResidualPredChart'
import FeatureImportance from './components/FeatureImportance'
import PredictPanel from './components/PredictPanel'

export default function App() {
  return (
    <div className="min-h-screen bg-tech-bg">
      <Navbar />

      <main className="max-w-7xl mx-auto px-4 md:px-6 pt-24 pb-16 space-y-12">
        {/* Hero标题 */}
        <section className="text-center py-8 animate-fade-in" id="overview">
          <h1 className="text-4xl md:text-5xl font-display font-extrabold text-tech-cyan tracking-wider glow-text mb-4">
            笔记本价格预测
          </h1>
          <p className="text-lg text-gray-400 font-body max-w-2xl mx-auto">
            基于 XGBoost 机器学习模型，结合 CPU、GPU、内存、硬盘等硬件配置特征，
            精准预测笔记本电脑市场价格 —— R² 达到 0.8522
          </p>
          <div className="flex justify-center gap-3 mt-6 flex-wrap">
            {['XGBoost', 'Random Forest', 'Ridge', '39 维特征', '1303 样本'].map((tag) => (
              <span
                key={tag}
                className="px-3 py-1 rounded-full text-xs font-body bg-tech-card border border-tech-border text-gray-400"
              >
                {tag}
              </span>
            ))}
          </div>
        </section>

        {/* 统计卡片 */}
        <section className="animate-slide-up">
          <h2 className="text-2xl font-display font-bold text-tech-cyan mb-6 tracking-wider glow-text">
            ◆ 数据概览
          </h2>
          <StatsCards />
        </section>

        {/* EDA图表 */}
        <EDACharts />

        {/* 模型评估 */}
        <ModelMetrics />

        {/* 残差与预测 */}
        <ResidualPredChart />

        {/* 特征重要性 */}
        <FeatureImportance />

        {/* 预测面板 */}
        <PredictPanel />

        {/* 底部 */}
        <footer className="text-center py-8 border-t border-tech-border">
          <p className="text-sm text-gray-600 font-body">
            LAPTOP PRICE AI &copy; 2026 &mdash; Powered by XGBoost + React + ECharts
          </p>
        </footer>
      </main>
    </div>
  )
}