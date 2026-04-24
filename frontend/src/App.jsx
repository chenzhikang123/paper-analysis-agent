import { useState, useEffect, useRef } from 'react'
import Sidebar from './components/Sidebar'
import ChatWindow from './components/ChatWindow'
import InputBar from './components/InputBar'
import { getPapers, analyzeStream, exportReport } from './api'

export default function App() {
  const [papers, setPapers] = useState([])
  const [selectedSingle, setSelectedSingle] = useState('')
  const [selectedMulti, setSelectedMulti] = useState([])
  const [activeTab, setActiveTab] = useState('single')
  const [enableWebSearch, setEnableWebSearch] = useState(false)

  const [singleMessages, setSingleMessages] = useState([])
  const [singleHistory, setSingleHistory] = useState([])

  const [compareMessages, setCompareMessages] = useState([])
  const [compareHistory, setCompareHistory] = useState([])

  const [loading, setLoading] = useState(false)
  const abortRef = useRef(null)

  const isCompare = activeTab === 'compare'
  const messages = isCompare ? compareMessages : singleMessages
  const history = isCompare ? compareHistory : singleHistory
  const turnCount = Math.floor(history.length / 2)
  const setMessages = isCompare ? setCompareMessages : setSingleMessages
  const setHistory = isCompare ? setCompareHistory : setSingleHistory

  useEffect(() => {
    getPapers().then(setPapers).catch(console.error)
  }, [])

  async function handleSend(query) {
    const mode = activeTab

    if (mode === 'compare' && selectedMulti.length < 2) {
      alert('请至少勾选两篇论文')
      return
    }

    const userMsg = { role: 'user', content: query }
    setMessages(prev => [...prev, userMsg, {
      role: 'assistant',
      content: '🔍 正在启动分析...',
      isStreaming: true,
      isNew: false,
      imageFiles: []
    }])
    setLoading(true)

    // 过滤空字符串，没选论文时传空数组
    const singlePapers = selectedSingle ? [selectedSingle] : []

    const payload = {
      query,
      mode,
      selected_papers: mode === 'single' ? singlePapers : selectedMulti,
      conversation_history: history,
      enable_web_search: enableWebSearch
    }

    const abort = analyzeStream(
      payload,

      (progressMsg) => {
        setMessages(prev => {
          const updated = [...prev]
          const lastIdx = updated.length - 1
          if (updated[lastIdx]?.isStreaming) {
            updated[lastIdx] = {
              ...updated[lastIdx],
              content: progressMsg
            }
          }
          return updated
        })
      },

      (result) => {
        const analysis = result.analysis || '分析失败，请重试'
        const score = result.critic_score
        const retries = result.retry_count || 0
        const imageFiles = result.image_files || []

        let footer = score ? `\n\n---\n*Critic评分：${score}/10*` : ''
        if (retries > 0) footer += `　·　*自我反思 ${retries} 次*`
        if (enableWebSearch) footer += `　·　*🌐 已联网搜索*`

        setMessages(prev => {
          const updated = [...prev]
          const lastIdx = updated.length - 1
          if (updated[lastIdx]?.isStreaming) {
            updated[lastIdx] = {
              role: 'assistant',
              content: analysis + footer,
              isStreaming: false,
              isNew: true,
              imageFiles
            }
          }
          return updated
        })

        setHistory(prev => [
          ...prev,
          { role: 'user', content: query },
          { role: 'assistant', content: analysis.slice(0, 600) }
        ])

        setLoading(false)
      },

      (errMsg) => {
        setMessages(prev => {
          const updated = [...prev]
          const lastIdx = updated.length - 1
          if (updated[lastIdx]?.isStreaming) {
            updated[lastIdx] = {
              role: 'assistant',
              content: `❌ 出错：${errMsg}`,
              isStreaming: false,
              isNew: false,
              imageFiles: []
            }
          }
          return updated
        })
        setLoading(false)
      }
    )

    abortRef.current = abort
  }

  function handleClear() {
    if (abortRef.current) {
      abortRef.current()
      abortRef.current = null
    }
    setMessages([])
    setHistory([])
    setLoading(false)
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
                    : 'border-transparent text-gray-500 hover:text-gray-700'
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>

          <div className="flex items-center gap-2">
            {currentPaperInfo ? (
              <div className="flex items-center gap-2 bg-indigo-50 text-indigo-600 text-xs px-3 py-1.5 rounded-full max-w-md">
                <span className="w-1.5 h-1.5 bg-indigo-500 rounded-full flex-shrink-0 animate-pulse" />
                <span className="truncate">{currentPaperInfo}</span>
              </div>
            ) : (
              <div className="text-xs text-gray-400">
                {activeTab === 'single'
                  ? '请选择一篇论文（或直接发消息聊天）'
                  : '请勾选至少两篇论文'}
              </div>
            )}
            {turnCount > 0 && (
              <div className="text-xs text-gray-400 bg-gray-100 px-2 py-1 rounded-full">
                {turnCount} 轮对话
              </div>
            )}
          </div>
        </div>

        <ChatWindow
          messages={messages}
          loading={loading}
          turnCount={turnCount}
        />

        <InputBar
          mode={activeTab}
          onSend={handleSend}
          onClear={handleClear}
          onExport={handleExport}
          loading={loading}
          turnCount={turnCount}
          enableWebSearch={enableWebSearch}
          setEnableWebSearch={setEnableWebSearch}
        />
      </div>
    </div>
  )
}