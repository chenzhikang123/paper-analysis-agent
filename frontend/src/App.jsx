import { useState, useEffect } from 'react'
import Sidebar from './components/Sidebar'
import ChatWindow from './components/ChatWindow'
import InputBar from './components/InputBar'
import { getPapers, analyzeSimple, exportReport } from './api'

export default function App() {
  const [papers, setPapers] = useState([])
  const [selectedSingle, setSelectedSingle] = useState('')
  const [selectedMulti, setSelectedMulti] = useState([])
  const [activeTab, setActiveTab] = useState('single')

  const [singleMessages, setSingleMessages] = useState([])
  const [singleHistory, setSingleHistory] = useState([])

  const [compareMessages, setCompareMessages] = useState([])
  const [compareHistory, setCompareHistory] = useState([])

  const [loading, setLoading] = useState(false)

  const isCompare = activeTab === 'compare'
  const messages = isCompare ? compareMessages : singleMessages
  const history = isCompare ? compareHistory : singleHistory
  const turnCount = Math.floor(history.length / 2)

  useEffect(() => {
    getPapers().then(setPapers).catch(console.error)
  }, [])

  async function handleSend(query) {
    const mode = activeTab

    if (mode === 'single' && !selectedSingle) {
      alert('请先在左侧选择一篇论文')
      return
    }
    if (mode === 'compare' && selectedMulti.length < 2) {
      alert('请至少勾选两篇论文')
      return
    }

    const userMsg = { role: 'user', content: query }
    const placeholderMsg = {
      role: 'assistant',
      content: '🔍 分析中...',
      isNew: false
    }

    const setMessages = mode === 'single' ? setSingleMessages : setCompareMessages
    setMessages(prev => [...prev, userMsg, placeholderMsg])
    setLoading(true)

    try {
      const result = await analyzeSimple({
        query,
        mode,
        selected_papers: mode === 'single' ? [selectedSingle] : selectedMulti,
        conversation_history: history
      })

      const analysis = result.analysis || '分析失败，请重试'
      const score = result.critic_score
      const retries = result.retry_count || 0

      let footer = score ? `\n\n---\n*Critic评分：${score}/10*` : ''
      if (retries > 0) footer += ` · 自我反思 ${retries} 次`

      const assistantMsg = {
        role: 'assistant',
        content: analysis + footer,
        isNew: true
      }

      setMessages(prev => [...prev.slice(0, -1), assistantMsg])

      const setHistory = mode === 'single' ? setSingleHistory : setCompareHistory
      setHistory(prev => [
        ...prev,
        { role: 'user', content: query },
        { role: 'assistant', content: analysis.slice(0, 600) }
      ])
    } catch (err) {
      const setMsg = mode === 'single' ? setSingleMessages : setCompareMessages
      setMsg(prev => [...prev.slice(0, -1), {
        role: 'assistant',
        content: `❌ 出错：${err.message}`,
        isNew: false
      }])
    }

    setLoading(false)
  }

  function handleClear() {
    if (activeTab === 'single') {
      setSingleMessages([])
      setSingleHistory([])
    } else {
      setCompareMessages([])
      setCompareHistory([])
    }
  }

  async function handleExport() {
    const msgs = isCompare ? compareMessages : singleMessages
    if (msgs.length === 0) { alert('暂无内容可导出'); return }
    try {
      const res = await exportReport(msgs)
      alert(res.message || '导出成功')
    } catch (err) {
      alert('导出失败：' + err.message)
    }
  }

  const currentPaperInfo = activeTab === 'single'
    ? (selectedSingle || null)
    : (selectedMulti.length > 0 ? selectedMulti.join(' · ') : null)

  return (
    <div className="flex h-screen bg-gray-50 overflow-hidden font-sans">

      <Sidebar
        papers={papers}
        selectedSingle={selectedSingle}
        setSelectedSingle={setSelectedSingle}
        selectedMulti={selectedMulti}
        setSelectedMulti={setSelectedMulti}
        onPapersChange={setPapers}
      />

      <div className="flex-1 flex flex-col overflow-hidden">

        {/* 顶部Tab栏 */}
        <div className="bg-white border-b border-gray-100 px-6 flex items-center justify-between">
          <div className="flex gap-1">
            {[
              { key: 'single', label: '单篇深度分析' },
              { key: 'compare', label: '多篇对比分析' }
            ].map(tab => (
              <button
                key={tab.key}
                onClick={() => setActiveTab(tab.key)}
                className={`px-4 py-4 text-sm font-medium border-b-2 transition-all ${
                  activeTab === tab.key
                    ? 'border-indigo-600 text-indigo-600'
                    : 'border-transparent text-gray-500 hover:text-gray-700 hover:border-gray-200'
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>

          {/* 当前论文状态 */}
          <div className="flex items-center gap-2">
            {currentPaperInfo ? (
              <div className="flex items-center gap-2 bg-indigo-50 text-indigo-600 text-xs px-3 py-1.5 rounded-full max-w-md">
                <span className="w-1.5 h-1.5 bg-indigo-500 rounded-full flex-shrink-0 animate-pulse"/>
                <span className="truncate">{currentPaperInfo}</span>
              </div>
            ) : (
              <div className="text-xs text-gray-400">
                {activeTab === 'single' ? '请选择一篇论文' : '请勾选至少两篇论文'}
              </div>
            )}
            {turnCount > 0 && (
              <div className="text-xs text-gray-400 bg-gray-100 px-2 py-1 rounded-full">
                {turnCount} 轮对话
              </div>
            )}
          </div>
        </div>

        {/* 聊天区域 */}
        <ChatWindow
          messages={messages}
          loading={loading}
          turnCount={turnCount}
        />

        {/* 输入区域 */}
        <InputBar
          mode={activeTab}
          onSend={handleSend}
          onClear={handleClear}
          onExport={handleExport}
          loading={loading}
          turnCount={turnCount}
        />
      </div>
    </div>
  )
}