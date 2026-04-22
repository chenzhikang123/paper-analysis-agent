import { useRef } from 'react'
import { uploadPaper } from '../api'

export default function Sidebar({
  papers,
  selectedSingle,
  setSelectedSingle,
  selectedMulti,
  setSelectedMulti,
  onPapersChange
}) {
  const fileRef = useRef(null)

  async function handleUpload(e) {
    const file = e.target.files[0]
    if (!file) return
    try {
      const res = await uploadPaper(file)
      if (res.success) {
        alert(res.message)
        onPapersChange(res.papers)
      } else {
        alert('上传失败：' + res.detail)
      }
    } catch (err) {
      alert('上传出错：' + err.message)
    }
    e.target.value = ''
  }

  function toggleMulti(paper) {
    if (selectedMulti.includes(paper)) {
      setSelectedMulti(selectedMulti.filter(p => p !== paper))
    } else {
      setSelectedMulti([...selectedMulti, paper])
    }
  }

  return (
    <div className="w-64 min-w-64 h-screen bg-zinc-900 flex flex-col overflow-y-auto">

      {/* Logo */}
      <div className="px-4 py-5 border-b border-zinc-800">
        <div className="text-white font-semibold text-base">论文分析助手</div>
        <div className="text-zinc-500 text-xs mt-1">Multi-Agent · RAG · Self-Reflection</div>
      </div>

      {/* 上传 */}
      <div className="px-3 pt-4 pb-2">
        <div className="text-zinc-500 text-xs uppercase tracking-wider mb-2 px-1">上传论文</div>
        <button
          onClick={() => fileRef.current.click()}
          className="w-full bg-indigo-600 hover:bg-indigo-500 text-white text-sm font-medium py-2 rounded-lg transition-colors"
        >
          + 选择PDF上传入库
        </button>
        <input ref={fileRef} type="file" accept=".pdf" className="hidden" onChange={handleUpload} />
      </div>

      <div className="mx-3 border-t border-zinc-800 my-3" />

      {/* 单篇选择 */}
      <div className="px-3 pb-2">
        <div className="text-zinc-500 text-xs uppercase tracking-wider mb-2 px-1">单篇分析（单选）</div>
        {papers.length === 0 ? (
          <div className="text-zinc-600 text-xs px-1">暂无论文，请先上传</div>
        ) : (
          papers.map(paper => (
            <button
              key={paper}
              onClick={() => setSelectedSingle(selectedSingle === paper ? '' : paper)}
              className={`w-full text-left text-xs px-3 py-2 rounded-lg mb-1 truncate transition-colors ${
                selectedSingle === paper
                  ? 'bg-indigo-600 text-white'
                  : 'text-zinc-400 hover:bg-zinc-800'
              }`}
              title={paper}
            >
              {paper}
            </button>
          ))
        )}
      </div>

      <div className="mx-3 border-t border-zinc-800 my-3" />

      {/* 多篇选择 */}
      <div className="px-3 pb-4">
        <div className="text-zinc-500 text-xs uppercase tracking-wider mb-2 px-1">对比分析（多选）</div>
        {papers.length === 0 ? (
          <div className="text-zinc-600 text-xs px-1">暂无论文，请先上传</div>
        ) : (
          papers.map(paper => (
            <button
              key={paper}
              onClick={() => toggleMulti(paper)}
              className={`w-full text-left text-xs px-3 py-2 rounded-lg mb-1 truncate transition-colors flex items-center gap-2 ${
                selectedMulti.includes(paper)
                  ? 'bg-indigo-600 text-white'
                  : 'text-zinc-400 hover:bg-zinc-800'
              }`}
              title={paper}
            >
              <span className={`w-3.5 h-3.5 rounded border flex-shrink-0 flex items-center justify-center ${
                selectedMulti.includes(paper)
                  ? 'bg-white border-white'
                  : 'border-zinc-600'
              }`}>
                {selectedMulti.includes(paper) && (
                  <svg className="w-2.5 h-2.5 text-indigo-600" fill="currentColor" viewBox="0 0 12 12">
                    <path d="M10 3L5 8.5 2 5.5" stroke="currentColor" strokeWidth="1.5" fill="none" strokeLinecap="round"/>
                  </svg>
                )}
              </span>
              <span className="truncate">{paper}</span>
            </button>
          ))
        )}
      </div>

    </div>
  )
}