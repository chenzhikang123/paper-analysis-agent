const BASE_URL = 'http://localhost:8000'

export async function getPapers() {
  const res = await fetch(`${BASE_URL}/api/papers`)
  const data = await res.json()
  return data.papers
}

export async function getPapersStats() {
  const res = await fetch(`${BASE_URL}/api/papers/stats`)
  return await res.json()
}

export async function uploadPaper(file, extractImages = true) {
  const formData = new FormData()
  formData.append('file', file)
  const res = await fetch(
    `${BASE_URL}/api/ingest?extract_images=${extractImages}`,
    { method: 'POST', body: formData }
  )
  return await res.json()
}

/**
 * 流式分析接口
 * onProgress: 每个Agent步骤的回调 (message: string) => void
 * onDone: 分析完成的回调 (result: {analysis, critic_score, retry_count}) => void
 * onError: 错误回调 (message: string) => void
 * 返回: abort函数，可以中断请求
 */
export function analyzeStream(payload, onProgress, onDone, onError) {
  const controller = new AbortController()

  fetch(`${BASE_URL}/api/analyze`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
    signal: controller.signal
  }).then(async res => {
    if (!res.ok) {
      const err = await res.json()
      onError(err.detail || '请求失败')
      return
    }

    const reader = res.body.getReader()
    const decoder = new TextDecoder()
    let buffer = ''
    let currentEvent = ''

    while (true) {
      const { done, value } = await reader.read()
      if (done) break

      buffer += decoder.decode(value, { stream: true })
      const lines = buffer.split('\n')
      buffer = lines.pop() // 保留不完整的行

      for (const line of lines) {
        if (line.startsWith('event: ')) {
          currentEvent = line.slice(7).trim()
        } else if (line.startsWith('data: ')) {
          try {
            const data = JSON.parse(line.slice(6))
            if (currentEvent === 'progress') {
              onProgress(data.message || '')
            } else if (currentEvent === 'done') {
              onDone(data)
            } else if (currentEvent === 'error') {
              onError(data.message || '分析出错')
            }
          } catch (e) {
            // JSON解析失败忽略
          }
          currentEvent = ''
        }
      }
    }
  }).catch(err => {
    if (err.name !== 'AbortError') {
      onError(err.message)
    }
  })

  // 返回abort函数供外部中断
  return () => controller.abort()
}

export async function analyzeSimple(payload) {
  const res = await fetch(`${BASE_URL}/api/analyze/simple`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload)
  })
  return await res.json()
}

export async function exportReport(messages) {
  const res = await fetch(`${BASE_URL}/api/export`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ messages })
  })
  return await res.json()
}