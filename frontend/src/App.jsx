import { useEffect, useState } from 'react'

const API_BASE = 'http://127.0.0.1:8000'

export default function App() {
  const [file, setFile] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [result, setResult] = useState(null)
  const [history, setHistory] = useState([])
  const [health, setHealth] = useState(null)

  const fetchMeta = async () => {
    try {
      const [hRes, histRes] = await Promise.all([
        fetch(`${API_BASE}/health`),
        fetch(`${API_BASE}/history`),
      ])
      if (hRes.ok) setHealth(await hRes.json())
      if (histRes.ok) {
        const data = await histRes.json()
        setHistory(data.items || [])
      }
    } catch {
      // Backend may still be starting
    }
  }

  useEffect(() => {
    fetchMeta()
  }, [])

  const handleAnalyze = async (selectedFile) => {
    const target = selectedFile || file
    if (!target) {
      setError('Please select a maize leaf image first.')
      return
    }
    setLoading(true)
    setError('')
    try {
      const formData = new FormData()
      formData.append('file', target)
      const res = await fetch(`${API_BASE}/predict`, {
        method: 'POST',
        body: formData,
      })
      if (!res.ok) {
        const err = await res.json().catch(() => ({}))
        throw new Error(err.detail || 'Prediction failed')
      }
      const data = await res.json()
      setResult(data)
      fetchMeta()
    } catch (e) {
      setError(e.message || 'Could not reach backend API')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="container">
      <header className="header">
        <div className="brand">
          <h1>MaizeGuard AI</h1>
          <p>Automated Maize Foliar Disease Classification, Severity Grading & Yield-Loss Assessment</p>
        </div>
        <div className="badge">
          {health ? `API Online • Mode: ${health.model_mode}` : 'Connecting to API...'}
        </div>
      </header>

      <section className="upload-card">
        <h3>Upload Maize Leaf Image</h3>
        <p style={{ color: '#4f6356', fontSize: '0.9rem', marginTop: 4 }}>
          Supports JPG, PNG, WEBP. Runs K-Means (K=2) ROI segmentation, disease classification, 0–9 severity grading, and Grad-CAM overlay.
        </p>
        <div className="upload-actions">
          <input
            type="file"
            accept="image/*"
            onChange={(e) => {
              const f = e.target.files?.[0] || null
              setFile(f)
              setError('')
            }}
          />
          <button className="btn" onClick={() => handleAnalyze()} disabled={loading || !file}>
            {loading ? 'Analyzing...' : 'Analyze Leaf'}
          </button>
        </div>
        {error && <div className="error">{error}</div>}
      </section>

      {result && (
        <>
          <section className="metrics-grid">
            <div className="metric-card">
              <div className="metric-label">Predicted Disease</div>
              <div className="metric-value">{result.predicted_class}</div>
              <div className="metric-sub">Confidence: {result.confidence}%</div>
            </div>
            <div className="metric-card">
              <div className="metric-label">Infected Leaf Area</div>
              <div className="metric-value">{result.infected_area_pct}%</div>
              <div className="metric-sub">Diseased pixels inside K=2 ROI</div>
            </div>
            <div className="metric-card">
              <div className="metric-label">0–9 Severity Grade</div>
              <div className="metric-value">{result.severity_grade} / 9</div>
              <div className="metric-sub">Band: {result.severity_band}</div>
            </div>
            <div className="metric-card">
              <div className="metric-label">Potential Yield-Loss Risk</div>
              <div className="metric-value">{result.yield_loss_risk}</div>
              <div className="metric-sub">Qualitative decision-support band</div>
            </div>
          </section>

          <section className="visuals-grid">
            <div className="visual-card">
              <strong>1. Original (224×224)</strong>
              <img src={result.images.original} alt="Original leaf" />
            </div>
            <div className="visual-card">
              <strong>2. K-Means (K=2) Leaf Mask</strong>
              <img src={result.images.mask} alt="K-Means mask" />
            </div>
            <div className="visual-card">
              <strong>3. Segmented Leaf ROI</strong>
              <img src={result.images.roi} alt="Segmented ROI" />
            </div>
            <div className="visual-card">
              <strong>4. Attention / Grad-CAM Overlay</strong>
              <img src={result.images.gradcam} alt="Grad-CAM overlay" />
            </div>
          </section>

          <section className="action-box">
            <strong>Recommended Action:</strong> {result.recommended_action}
            <div className="disclaimer">
              Note: Yield-loss estimates are decision-support indications and require agricultural validation before field deployment.
            </div>
          </section>
        </>
      )}

      <section className="history-card">
        <h3>Recent Field Scans</h3>
        {history.length === 0 ? (
          <p style={{ color: '#5c7063', marginTop: 8 }}>No scans yet. Upload a leaf image above to begin.</p>
        ) : (
          <table>
            <thead>
              <tr>
                <th>Time</th>
                <th>File</th>
                <th>Disease</th>
                <th>Confidence</th>
                <th>Infected %</th>
                <th>Severity</th>
                <th>Yield Risk</th>
              </tr>
            </thead>
            <tbody>
              {history.map((item, idx) => (
                <tr key={idx}>
                  <td>{item.timestamp}</td>
                  <td>{item.filename}</td>
                  <td>{item.predicted_class}</td>
                  <td>{item.confidence}%</td>
                  <td>{item.infected_area_pct}%</td>
                  <td>{item.severity_grade}/9</td>
                  <td>{item.yield_loss_risk}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </section>
    </div>
  )
}
