import { useState, useRef, useEffect } from 'react'

const EXAMPLES = {
  single: [
    '这篇论文的主要创新点是什么？',
    '实验结果如何？有什么优势？',
    '有哪些局限性？',
    '请给出改进建议',
  ],
  compare: [
    '这几篇论文的核心方法有什么异同？',
    '哪篇论文性能最好？',
    '从落地角度看哪篇最实用？',
    '各自的局限性是什么？',
  ]
}

export default function InputBar({
  mode,
  onSend,
  onClear,
  onExport,
  loading,
  turnCount,
  enableWebSearch,
  setEnableWebSearch
}) {
  const [input, setInput] = useState('')
  const textareaRef = useRef(null)

  useEffect(() => {
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto'
      textareaRef.current.style.height =
        Math.min(textareaRef.current.scrollHeight, 120) + 'px'
    }
  }, [input])

  function handleSend() {
    if (!input.trim() || loading) return
    onSend(input.trim())
    setInput('')
  }

  function handleKeyDown(e) {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      handleSend()
    }
  }

  const examples = EXAMPLES[mode] || EXAMPLES.single

  return (
    <div className="bg-white border-t border-gray-100">

      {/* 示例问题 */}
      <div className="px-6 pt-3 pb-2 flex flex-wrap gap-2">
        {examples.map(ex => (
          <button
            key={ex}
            onClick={() => {
              setInput(ex)
              textareaRef.current?.focus()
            }}
            className="text-xs px-3 py-1.5 rounded-full bg-gray-50 border border-gray-200 text-gray-500 hover:bg-indigo-50 hover:border-indigo-200 hover:text-indigo-600 transition-all"
          >
            {ex}
          </button>
        ))}
      </div>

      {/* 输入区域 */}
      <div className="px-4 pb-2">
        <div className={`flex items-end gap-3 bg-gray-50 border rounded-2xl px-4 py-3 transition-all ${
          loading
            ? 'border-gray-200'
            : 'border-gray-200 focus-within:border-indigo-400 focus-within:bg-white focus-within:shadow-sm'
        }`}>
          <textarea
            ref={textareaRef}
            value={input}
            onChange={e => setInput(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder={
              loading
                ? 'Agent 分析中，请稍候...'
                : 'Enter 发送，Shift+Enter 换行，支持直接闲聊'
            }
            disabled={loading}
            rows={1}
            className="flex-1 bg-transparent outline-none text-sm text-gray-800 placeholder-gray-400 resize-none leading-relaxed disabled:cursor-not-allowed"
            style={{ minHeight: '24px', maxHeight: '120px' }}
          />

          <div className="flex items-center gap-2 flex-shrink-0">
            {turnCount > 0 && (
              <span className="text-xs text-gray-400 hidden sm:block">
                第{turnCount}轮
              </span>
            )}
            <button
              onClick={handleSend}
              disabled={!input.trim() || loading}
              className={`w-8 h-8 rounded-xl flex items-center justify-center transition-all ${
                input.trim() && !loading
                  ? 'bg-indigo-600 hover:bg-indigo-500 text-white shadow-sm'
                  : 'bg-gray-200 text-gray-400 cursor-not-allowed'
              }`}
            >
              {loading ? (
                <svg className="w-4 h-4 animate-spin" fill="none" viewBox="0 0 24 24">
                  <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4"/>
                  <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z"/>
                </svg>
              ) : (
                <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 19l9 2-9-18-9 18 9-2zm0 0v-8"/>
                </svg>
              )}
            </button>
          </div>
        </div>

        {/* 底部工具栏 */}
        <div className="flex items-center justify-between mt-2 px-1">
          <div className="flex items-center gap-3">

            {/* 联网搜索开关 */}
            <button
              onClick={() => setEnableWebSearch(!enableWebSearch)}
              className={`flex items-center gap-1.5 text-xs px-2.5 py-1 rounded-full border transition-all ${
                enableWebSearch
                  ? 'bg-green-50 border-green-300 text-green-600'
                  : 'bg-gray-50 border-gray-200 text-gray-400 hover:border-gray-300'
              }`}
            >
              <svg className="w-3 h-3" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
                  d="M21 12a9 9 0 01-9 9m9-9a9 9 0 00-9-9m9 9H3m9 9a9 9 0 01-9-9m9 9c1.657 0 3-4.03 3-9s-1.343-9-3-9m0 18c-1.657 0-3-4.03-3-9s1.343-9 3-9m-9 9a9 9 0 019-9"/>
              </svg>
              {enableWebSearch ? '联网搜索 开' : '联网搜索 关'}
            </button>

            <div className="w-px h-3 bg-gray-200" />

            <button
              onClick={onClear}
              className="text-xs text-gray-400 hover:text-gray-600 transition-colors flex items-center gap-1"
            >
              <svg className="w-3 h-3" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
                  d="M19 7l-.867 12.142A2 2 0 0116.138 21H7.862a2 2 0 01-1.995-1.858L5 7m5 4v6m4-6v6m1-10V4a1 1 0 00-1-1h-4a1 1 0 00-1 1v3M4 7h16"/>
              </svg>
              清空对话
            </button>

            <button
              onClick={onExport}
              className="text-xs text-gray-400 hover:text-gray-600 transition-colors flex items-center gap-1"
            >
              <svg className="w-3 h-3" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
                  d="M4 16v1a3 3 0 003 3h10a3 3 0 003-3v-1m-4-4l-4 4m0 0l-4-4m4 4V4"/>
              </svg>
              导出报告
            </button>
          </div>

          <p className="text-xs text-gray-300">AI可能出错，请核实重要信息</p>
        </div>
      </div>
    </div>
  )
}