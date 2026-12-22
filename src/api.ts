/**
 * API Service for live TriBioNode Model Predictions
 * Use the deployed model service in production and allow local development overrides.
 */

export interface ConformerGeometry {
  atoms: { element: string; position: number[] }[]
  bonds: { start: number; end: number; order: number }[]
  method: string
}

export interface Measurement {
  name: string
  logS: number
  split: 'training' | 'validation' | 'test'
  line: number
}

export interface LivePredictionResult {
  measurements: Measurement[]
  measurementSource: string
  success: boolean
  smiles: string
  canonicalSmiles: string
  predictions: {
    view1: number
    view2: number
    view3: number
    fused: number
  }
  gates: number[]
  metrics: {
    atoms: number
    rings: number
    mass: number
    logP?: number
    tpsa?: number
  }
  structureSvg?: string | null
  conformer?: ConformerGeometry | null
  modelSource: string
}

export interface BackendHealth {
  healthy: boolean
  modelLoaded: boolean
  s3Bucket?: string
  s3Key?: string
  engine?: string
  error?: string
}

export function getApiBaseUrl(): string {
  if (import.meta.env.PROD) return '/api'
  const envUrl = import.meta.env.VITE_API_ENDPOINT
  if (envUrl && typeof envUrl === 'string' && envUrl.trim()) {
    return envUrl.trim().replace(/\/+$/, '')
  }
  return '/api'
}

export async function checkBackendHealth(): Promise<BackendHealth> {
  const baseUrl = getApiBaseUrl()
  const controller = new AbortController()
  const timeoutId = setTimeout(() => controller.abort(), 3500)

  try {
    const res = await fetch(`${baseUrl}/health`, {
      method: 'GET',
      signal: controller.signal,
      headers: { Accept: 'application/json' },
    })
    clearTimeout(timeoutId)
    if (!res.ok) {
      return { healthy: false, modelLoaded: false, error: `HTTP ${res.status}` }
    }
    const data = await res.json()
    return {
      healthy: true,
      modelLoaded: Boolean(data.modelLoaded),
      s3Bucket: data.s3Bucket,
      s3Key: data.s3Key,
      engine: data.engine,
    }
  } catch (err: unknown) {
    clearTimeout(timeoutId)
    const message = err instanceof Error ? err.message : 'Connection failed'
    return { healthy: false, modelLoaded: false, error: message }
  }
}

/**
 * Sends a SMILES sequence to the backend for live model prediction
 */
export async function predictSmiles(smiles: string): Promise<LivePredictionResult> {
  const cleanSmiles = smiles.trim()
  if (!cleanSmiles) {
    throw new Error('Please enter a valid SMILES sequence.')
  }

  const baseUrl = getApiBaseUrl()
  const controller = new AbortController()
  const timeoutId = setTimeout(() => controller.abort(), 45000)

  try {
    const res = await fetch(`${baseUrl}/predict`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Accept: 'application/json',
      },
      body: JSON.stringify({ smiles: cleanSmiles }),
      signal: controller.signal,
    })
    clearTimeout(timeoutId)

    if (!res.ok) {
      let errorDetail = `Server error (HTTP ${res.status})`
      try {
        const errorJson = await res.json()
        if (errorJson.detail) errorDetail = errorJson.detail
      } catch {
        // use fallback message
      }
      throw new Error(errorDetail)
    }

    const data: LivePredictionResult = await res.json()
    if (!data.success || !data.modelSource?.startsWith('TriBioNode v2 ONNX ')) {
      throw new Error('The trained model is unavailable. Please try again later.')
    }
    if (!Array.isArray(data.measurements) || !data.measurements.every(row => Number.isFinite(row.logS))) {
      throw new Error('Could not verify the experimental reference. Please retry.')
    }
    return data
  } finally {
    clearTimeout(timeoutId)
  }
}
