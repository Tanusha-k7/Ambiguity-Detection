import { LABEL_NAMES } from "../constants/labels";

/**
 * API client for the SRS Ambiguity Detector FastAPI backend
 */

const API_BASE = (
  import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8001"
).replace(/\/+$/, "");

async function request(path, options) {
  let response;

  try {
    response = await fetch(`${API_BASE}${path}`, options);
  } catch {
    throw new Error(
      `Cannot reach the backend at ${API_BASE}. Make sure the FastAPI server is running.`
    );
  }

  const data = await response.json().catch(() => null);

  if (!response.ok) {
    const detail = data?.detail;
    const message = Array.isArray(detail)
      ? detail.map((item) => item.msg).filter(Boolean).join(" ")
      : detail;

    throw new Error(
      message || `The backend request failed (${response.status}).`
    );
  }

  return data;
}

/**
 * Health check — returns { status, model_loaded, model_path }
 */
export async function checkHealth() {
  return request("/api/health");
}

/**
 * Fetch label metadata — returns { labels: [...] }
 */
export async function fetchLabels() {
  return request("/api/labels");
}

/**
 * Analyze a document file.
 * @param {File} file — the uploaded .txt or .pdf file
 * @param {number} maxSentences — max sentences to analyze
 * @returns analysis results JSON
 */
export async function analyzeDocument(file, maxSentences = 50) {
  const formData = new FormData();
  formData.append("file", file);

  const result = await request(
    `/api/analyze?max_sentences=${encodeURIComponent(maxSentences)}`,
    { method: "POST", body: formData }
  );

  if (!Array.isArray(result?.results)) {
    throw new Error("The backend returned an unexpected analysis response.");
  }

  if (
    !result.model_loaded ||
    result.results.some(
      (sentence) => !LABEL_NAMES.includes(sentence.model_label)
    )
  ) {
    throw new Error(
      "The backend did not return a valid RoBERTa prediction for every sentence."
    );
  }

  const counts = Object.fromEntries(LABEL_NAMES.map((label) => [label, 0]));

  for (const prediction of result.results) {
    const confidence = prediction.model_confidence;
    const predictedProbability =
      prediction.model_probabilities?.[prediction.model_label];

    if (
      !Number.isFinite(confidence) ||
      !Number.isFinite(predictedProbability) ||
      Math.abs(confidence - predictedProbability) > 0.0001
    ) {
      throw new Error(
        "The backend returned a confidence score inconsistent with its predicted category."
      );
    }

    counts[prediction.model_label] += 1;
  }

  if (
    LABEL_NAMES.some(
      (label) => result.summary?.[label] !== counts[label]
    )
  ) {
    throw new Error(
      "The backend summary does not match the sentence-level RoBERTa predictions."
    );
  }

  return { ...result, summary: counts };
}
