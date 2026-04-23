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
    {
      method: 'POST',
      body: formData
    }
  )
  return await res.json()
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