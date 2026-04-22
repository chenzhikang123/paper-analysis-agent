const BASE_URL = 'http://localhost:8000'

// 获取已入库论文列表
export async function getPapers() {
  const res = await fetch(`${BASE_URL}/api/papers`)
  const data = await res.json()
  return data.papers
}

// 上传PDF入库
export async function uploadPaper(file) {
  const formData = new FormData()
  formData.append('file', file)
  const res = await fetch(`${BASE_URL}/api/ingest`, {
    method: 'POST',
    body: formData
  })
  return await res.json()
}

// 流式分析（SSE）
// onStep: 每个进度回调
// onDone: 完成回调，返回分析结果
// onError: 错误回调
export function analyzeStream(payload, onStep, onDone, onError) {
  fetch(`${BASE_URL}/api/analyze`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload)
  }).then(async (res) => {
    const reader = res.body.getReader()
    const decoder = new TextDecoder()
    let buffer = ''

    while (true) {
      const { done, value } = await reader.read()
      if (done) break

      buffer += decoder.decode(value, { stream: true })
      const lines = buffer.split('\n')
      buffer = lines.pop()

      for (const line of lines) {
        if (line.startsWith('event: ')) {
          // 事件类型在下一行data里处理
        } else if (line.startsWith('data: ')) {
          try {
            const json = JSON.parse(line.slice(6))
            // 根据上一行event判断类型
            const eventLine = lines[lines.indexOf(line) - 1] || ''
            const eventType = eventLine.replace('event: ', '').trim()

            if (eventType === 'progress') onStep(json.message)
            else if (eventType === 'done') onDone(json)
            else if (eventType === 'error') onError(json.message)
          } catch (e) {}
        }
      }
    }
  }).catch(onError)
}

// 简单分析（非流式，备用）
export async function analyzeSimple(payload) {
  const res = await fetch(`${BASE_URL}/api/analyze/simple`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload)
  })
  return await res.json()
}

// 导出报告
export async function exportReport(messages) {
  const res = await fetch(`${BASE_URL}/api/export`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ messages })
  })
  return await res.json()
}