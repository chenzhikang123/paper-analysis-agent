import { useRef, useState, useEffect } from 'react'
import { uploadPaper, getPapersStats } from '../api'

function PaperItem({ paper, selected, onClick, isMulti, stat }) {
  return (
    <button
      onClick={onClick}
      className={`w-full text-left px-3 py-2 rounded-lg mb-1 transition-colors ${
        selected ? 'bg-indigo-600 text-white' : 'text-zinc-400 hover:bg-zinc-800'
      }`}
      title={paper}
    >
      <div className="flex items-center gap-2">
        {isMulti && (
          <span className={`w-3.5 h-3.5 rounded border flex-shrink-0 flex items-center justify-center ${
            selected ? 'bg-white border-white' : 'border-zinc-600'
          }`}>
            {selected && (
              <svg className="w-2.5 h-2.5 text-indigo-600" fill="none" stroke="currentColor" viewBox="0 0 12 12">
                <path d="M2 6l3 3 5-5" strokeWidth="1.5" strokeLinecap="round"/>
              </svg>
            )}
          </span>
        )}
        <span className="truncate text-xs flex-1">{paper}</span>
      </div>
      {stat && (
        <div className={`flex gap-2 mt-1 text-xs ${selected ? 'text-indigo-200' : 'text-zinc-600'}`}>
          <span>文字 {stat.text_chunks}</span>
          {stat.image_chunks > 0 && (
            <span className={selected ? 'text-yellow-300' : 'text-yellow-500'}>
              图表 {stat.image_chunks}
            </span>
          )}
        </div>
      )}
    </button>
  )
}

export default function Sidebar({
  papers,
  selectedSingle,
  setSelectedSingle,
  selectedMulti,
  setSelectedMulti,
  onPapersChange
}) {
  const fileRef = useRef(null)
  const [extractImages, setExtractImages] = useState(true)
  const [uploading, setUploading] = useState(false)
  const [stats, setStats] = useState({})

  useEffect(() => {
    if (papers.length > 0) {
      getPapersStats().then(res => {
        const map = {}
        res.stats?.forEach(s => { map[s.source] = s })
        setStats(map)
      }).catch(() => {})
    }
  }, [papers])

  async function handleUpload(e) {
    const file = e.target.files[0]
    if (!file) return
    setUploading(true)
    try {
      const res = await uploadPaper(file, extractImages)
      if (res.success) {
        alert(res.message)
        onPapersChange(res.papers)
      } else {
        alert('上传失败：' + (res.detail || '未知错误'))
      }
    } catch (err) {
      alert('上传出错：' + err.message)
    }
    setUploading(false)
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

      <div className="px-4 py-5 border-b border-zinc-800">
        <div className="text-white font-semibold text-base">论文分析助手</div>
        <div className="text-zinc-500 text-xs mt-1">
          Multi-Agent · RAG · VLM · Self-Reflection
        </div>
      </div>

      <div className="px-3 pt-4 pb-2">
        <div className="text-zinc-500 text-xs uppercase tracking-wider mb-2 px-1">
          上传论文
        </div>

        <label className="flex items-center gap-2 px-1 mb-2 cursor-pointer">
          <input
            type="checkbox"
            checked={extractImages}
            onChange={e => setExtractImages(e.target.checked)}
            className="w-3.5 h-3.5 accent-indigo-500"
          />
          <span className="text-zinc-400 text-xs">开启图表解析（VLM）</span>
        </label>

        <button
          onClick={() => fileRef.current.click()}
          disabled={uploading}
          className="w-full bg-indigo-600 hover:bg-indigo-500 disabled:bg-indigo-800 text-white text-sm font-medium py-2 rounded-lg transition-colors"
        >
          {uploading ? '入库中...' : '+ 选择PDF上传入库'}
        </button>
        <input
          ref={fileRef}
          type="file"
          accept=".pdf"
          className="hidden"
          onChange={handleUpload}
        />

        {extractImages && (
          <div className="text-zinc-600 text-xs mt-1.5 px-1">
            开启后入库较慢，支持图表内容检索
          </div>
        )}
      </div>

      <div className="mx-3 border-t border-zinc-800 my-3" />

      <div className="px-3 pb-2">
        <div className="text-zinc-500 text-xs uppercase tracking-wider mb-2 px-1">
          单篇分析（单选）
        </div>
        {papers.length === 0 ? (
          <div className="text-zinc-600 text-xs px-1">暂无论文，请先上传</div>
        ) : (
          papers.map(paper => (
            <PaperItem
              key={paper}
              paper={paper}
              selected={selectedSingle === paper}
              onClick={() => setSelectedSingle(selectedSingle === paper ? '' : paper)}
              isMulti={false}
              stat={stats[paper]}
            />
          ))
        )}
      </div>

      <div className="mx-3 border-t border-zinc-800 my-3" />

      <div className="px-3 pb-4">
        <div className="text-zinc-500 text-xs uppercase tracking-wider mb-2 px-1">
          对比分析（多选）
        </div>
        {papers.length === 0 ? (
          <div className="text-zinc-600 text-xs px-1">暂无论文，请先上传</div>
        ) : (
          papers.map(paper => (
            <PaperItem
              key={paper}
              paper={paper}
              selected={selectedMulti.includes(paper)}
              onClick={() => toggleMulti(paper)}
              isMulti={true}
              stat={stats[paper]}
            />
          ))
        )}
      </div>

    </div>
  )
}