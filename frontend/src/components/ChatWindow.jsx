import { useEffect, useRef, useState } from 'react'
import ReactMarkdown from 'react-markdown'
import { getImageUrl } from '../api'

function TypingMessage({ content }) {
  const [displayed, setDisplayed] = useState('')
  const [done, setDone] = useState(false)

  useEffect(() => {
    if (done) return
    let i = 0
    const timer = setInterval(() => {
      if (i < content.length) {
        setDisplayed(content.slice(0, i + 1))
        i++
      } else {
        setDone(true)
        clearInterval(timer)
      }
    }, 6)
    return () => clearInterval(timer)
  }, [content])

  return (
    <div className="prose prose-sm max-w-none text-gray-800">
      <ReactMarkdown>{displayed}</ReactMarkdown>
    </div>
  )
}

function Avatar({ role }) {
  if (role === 'user') {
    return (
      <div className="w-8 h-8 rounded-full bg-indigo-600 flex items-center justify-center flex-shrink-0 text-white text-xs font-semibold shadow-sm">
        我
      </div>
    )
  }
  return (
    <div className="w-8 h-8 rounded-full bg-gradient-to-br from-indigo-500 to-purple-600 flex items-center justify-center flex-shrink-0 shadow-sm">
      <svg className="w-4 h-4 text-white" viewBox="0 0 24 24" fill="currentColor">
        <path d="M12 2C6.48 2 2 6.48 2 12s4.48 10 10 10 10-4.48 10-10S17.52 2 12 2zm-2 14.5v-9l6 4.5-6 4.5z"/>
      </svg>
    </div>
  )
}

function ImageGallery({ imageFiles }) {
  const [expanded, setExpanded] = useState(null)

  if (!imageFiles || imageFiles.length === 0) return null

  return (
    <div className="mt-3">
      <div className="text-xs text-gray-400 mb-2 flex items-center gap-1">
        <svg className="w-3 h-3" fill="none" stroke="currentColor" viewBox="0 0 24 24">
          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
            d="M4 16l4.586-4.586a2 2 0 012.828 0L16 16m-2-2l1.586-1.586a2 2 0 012.828 0L20 14m-6-6h.01M6 20h12a2 2 0 002-2V6a2 2 0 00-2-2H6a2 2 0 00-2 2v12a2 2 0 002 2z"/>
        </svg>
        检索到 {imageFiles.length} 张相关图表
      </div>

      <div className="flex flex-wrap gap-2">
        {imageFiles.map((file, idx) => (
          <div key={idx} className="relative group">
            <img
              src={getImageUrl(file)}
              alt={`图表${idx + 1}`}
              className="h-24 w-auto max-w-32 object-cover rounded-lg border border-gray-100 cursor-pointer hover:shadow-md transition-shadow"
              onClick={() => setExpanded(file)}
              onError={e => { e.target.style.display = 'none' }}
            />
            <div className="absolute bottom-1 left-1 bg-black/50 text-white text-xs px-1.5 py-0.5 rounded opacity-0 group-hover:opacity-100 transition-opacity">
              图表{idx + 1}
            </div>
          </div>
        ))}
      </div>

      {/* 图片放大预览 */}
      {expanded && (
        <div
          className="fixed inset-0 bg-black/70 z-50 flex items-center justify-center p-4"
          onClick={() => setExpanded(null)}
        >
          <div className="relative max-w-4xl max-h-full">
            <img
              src={getImageUrl(expanded)}
              alt="图表预览"
              className="max-w-full max-h-screen object-contain rounded-lg shadow-2xl"
            />
            <button
              className="absolute top-2 right-2 bg-white/20 hover:bg-white/40 text-white rounded-full w-8 h-8 flex items-center justify-center text-lg transition-colors"
              onClick={() => setExpanded(null)}
            >
              ×
            </button>
            <div className="absolute bottom-2 left-2 bg-black/50 text-white text-xs px-2 py-1 rounded">
              点击任意处关闭
            </div>
          </div>
        </div>
      )}
    </div>
  )
}

export default function ChatWindow({ messages, loading, turnCount }) {
  const bottomRef = useRef(null)

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, loading])

  if (messages.length === 0 && !loading) {
    return (
      <div className="flex-1 flex flex-col items-center justify-center gap-6 px-4">
        <div className="w-16 h-16 rounded-2xl bg-gradient-to-br from-indigo-500 to-purple-600 flex items-center justify-center shadow-lg">
          <svg className="w-8 h-8 text-white" viewBox="0 0 24 24" fill="currentColor">
            <path d="M12 2C6.48 2 2 6.48 2 12s4.48 10 10 10 10-4.48 10-10S17.52 2 12 2zm-2 14.5v-9l6 4.5-6 4.5z"/>
          </svg>
        </div>
        <div className="text-center">
          <h2 className="text-xl font-semibold text-gray-800 mb-2">论文分析助手</h2>
          <p className="text-gray-500 text-sm">选择左侧论文，开始提问</p>
          <p className="text-gray-400 text-xs mt-1">
            支持多轮追问 · 多模态图表理解 · MCP工具扩展
          </p>
        </div>
        <div className="grid grid-cols-2 gap-3 max-w-lg w-full">
          {[
            { icon: '🔬', text: '分析论文创新点' },
            { icon: '📊', text: '解读实验图表' },
            { icon: '⚖️', text: '多篇论文对比' },
            { icon: '💡', text: '提出改进建议' },
          ].map(item => (
            <div
              key={item.text}
              className="bg-white border border-gray-100 rounded-xl p-3 text-sm text-gray-600 shadow-sm hover:shadow-md hover:border-indigo-100 transition-all cursor-default"
            >
              <span className="mr-2">{item.icon}</span>{item.text}
            </div>
          ))}
        </div>
      </div>
    )
  }

  return (
    <div className="flex-1 overflow-y-auto py-6 px-4 space-y-6">

      {turnCount > 0 && (
        <div className="flex items-center justify-center">
          <div className="text-xs text-gray-400 bg-gray-100 px-3 py-1 rounded-full">
            第 {turnCount} 轮对话
          </div>
        </div>
      )}

      {messages.map((msg, i) => (
        <div
          key={i}
          className={`flex gap-3 ${msg.role === 'user' ? 'flex-row-reverse' : 'flex-row'} items-start`}
        >
          <Avatar role={msg.role} />
          <div className={`max-w-3xl flex flex-col ${msg.role === 'user' ? 'items-end' : 'items-start'}`}>
            <div className={`text-xs mb-1 text-gray-400 ${msg.role === 'user' ? 'text-right' : 'text-left'}`}>
              {msg.role === 'user' ? '你' : 'AI 助手'}
            </div>
            <div className={`rounded-2xl px-4 py-3 text-sm leading-relaxed ${
              msg.role === 'user'
                ? 'bg-indigo-600 text-white rounded-tr-sm shadow-sm'
                : 'bg-white border border-gray-100 shadow-sm rounded-tl-sm'
            }`}>
              {msg.role === 'user' ? (
                <p className="whitespace-pre-wrap">{msg.content}</p>
              ) : (
                msg.isNew ? (
                  <TypingMessage content={msg.content} />
                ) : (
                  <div className="prose prose-sm max-w-none text-gray-800 prose-headings:text-gray-800">
                    <ReactMarkdown>{msg.content}</ReactMarkdown>
                  </div>
                )
              )}
            </div>

            {/* 图片展示区域 */}
            {msg.role === 'assistant' && msg.imageFiles && msg.imageFiles.length > 0 && (
              <div className="w-full mt-1">
                <ImageGallery imageFiles={msg.imageFiles} />
              </div>
            )}
          </div>
        </div>
      ))}

      {loading && (
        <div className="flex gap-3 items-start">
          <Avatar role="assistant" />
          <div className="flex flex-col items-start">
            <div className="text-xs text-gray-400 mb-1">AI 助手</div>
            <div className="bg-white border border-gray-100 shadow-sm rounded-2xl rounded-tl-sm px-4 py-3">
              <div className="flex items-center gap-3 text-gray-500 text-sm">
                <div className="flex gap-1">
                  {[0, 150, 300].map(delay => (
                    <span
                      key={delay}
                      className="w-2 h-2 bg-indigo-400 rounded-full animate-bounce"
                      style={{ animationDelay: `${delay}ms` }}
                    />
                  ))}
                </div>
                <span className="text-gray-400">Agent 分析中...</span>
              </div>
            </div>
          </div>
        </div>
      )}

      <div ref={bottomRef} />
    </div>
  )
}