import { Laptop, Cpu, BarChart3 } from 'lucide-react'

export default function Navbar() {
  return (
    <nav className="fixed top-0 left-0 right-0 z-50 bg-tech-bg bg-opacity-70 backdrop-blur-xl border-b border-tech-border">
      <div className="max-w-7xl mx-auto px-6 h-16 flex items-center justify-between">
        <div className="flex items-center gap-3">
          <div className="w-10 h-10 rounded-lg bg-tech-cyan bg-opacity-15 flex items-center justify-center">
            <Laptop className="w-5 h-5 text-tech-cyan" />
          </div>
          <div>
            <h1 className="text-lg font-display font-bold text-tech-cyan tracking-wider glow-text">
              LAPTOP PRICE AI
            </h1>
            <p className="text-xs text-gray-500 font-body tracking-wide">笔记本价格预测可视化系统</p>
          </div>
        </div>
        <div className="hidden md:flex items-center gap-6 text-sm text-gray-400 font-body">
          <a href="#overview" className="hover:text-tech-cyan transition-colors flex items-center gap-1.5">
            <BarChart3 className="w-4 h-4" /> 数据概览
          </a>
          <a href="#eda" className="hover:text-tech-cyan transition-colors flex items-center gap-1.5">
            <BarChart3 className="w-4 h-4" /> EDA分析
          </a>
          <a href="#metrics" className="hover:text-tech-cyan transition-colors flex items-center gap-1.5">
            <Cpu className="w-4 h-4" /> 模型评估
          </a>
          <a href="#predict" className="hover:text-tech-cyan transition-colors flex items-center gap-1.5">
            <Cpu className="w-4 h-4" /> 价格预测
          </a>
        </div>
      </div>
    </nav>
  )
}