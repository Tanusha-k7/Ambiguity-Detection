import { useState } from "react";
import { LABELS, LABELS_BY_NAME } from "../constants/labels";
import SentenceExplanation from "./SentenceExplanation";

export default function SentenceResult({ result, index }) {
  const {
    sentence,
    model_label,
    model_confidence,
    model_probabilities,
    rule_label,
    rule_flags,
  } = result;
  const modelCategory = LABELS_BY_NAME[model_label] ?? LABELS_BY_NAME.Clean;
  const ruleCategory = LABELS_BY_NAME[rule_label] ?? LABELS_BY_NAME.Clean;
  const [expanded, setExpanded] = useState(
    model_label !== "Clean" || rule_label !== "Clean"
  );
  const preview =
    sentence.length > 90 ? `${sentence.slice(0, 90)}…` : sentence;
  const sortedProbabilities = LABELS.map(({ name, color }) => ({
    name,
    color,
    probability: model_probabilities[name],
  })).sort((left, right) => right.probability - left.probability);

  const toggleExpanded = () => setExpanded((current) => !current);

  return (
    <article
      className="result-card"
      style={{ animationDelay: `${index * 30}ms` }}
    >
      <div
        className="result-card-header"
        onClick={toggleExpanded}
        role="button"
        tabIndex={0}
        onKeyDown={(event) => {
          if (event.key === "Enter" || event.key === " ") {
            event.preventDefault();
            toggleExpanded();
          }
        }}
        aria-expanded={expanded}
        aria-controls={`result-body-${index}`}
        id={`result-header-${index}`}
      >
        <div
          className="result-card-indicator"
          style={{ backgroundColor: modelCategory.color }}
          aria-hidden="true"
        />
        <div className="result-card-labels">
          <span
            className="result-pill"
            style={{
              backgroundColor: modelCategory.background,
              color: modelCategory.textColor,
            }}
          >
            RoBERTa: {model_label}
          </span>
          <span
            className="result-pill"
            style={{
              backgroundColor: ruleCategory.background,
              color: ruleCategory.textColor,
            }}
          >
            Rules: {rule_label}
          </span>
        </div>
        <span className="result-sentence-preview">{preview}</span>
        <span
          className={`result-chevron ${expanded ? "open" : ""}`}
          aria-hidden="true"
        >
          ▼
        </span>
      </div>

      <div
        className={`result-card-body ${expanded ? "expanded" : ""}`}
        id={`result-body-${index}`}
        aria-labelledby={`result-header-${index}`}
      >
        <p
          className="result-sentence-full"
          style={{
            backgroundColor: modelCategory.background,
            borderColor: modelCategory.color,
            color: modelCategory.textColor,
          }}
        >
          {sentence}
        </p>

        <SentenceExplanation sentence={sentence} modelLabel={model_label} />

        <section
          className="confidence-section"
          aria-label="RoBERTa confidence for the predicted category"
        >
          <div className="confidence-label">RoBERTa confidence</div>
          <div
            className="confidence-bar-bg"
            role="meter"
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={Number((model_confidence * 100).toFixed(1))}
            aria-label={`${model_label} confidence`}
          >
            <div
              className="confidence-bar-fill"
              style={{
                width: `${(model_confidence * 100).toFixed(1)}%`,
                backgroundColor: modelCategory.color,
              }}
            />
          </div>
          <div className="confidence-value">
            {(model_confidence * 100).toFixed(1)}%
          </div>
        </section>

        <div className="result-detail-grid">
          <section aria-label="RoBERTa class probabilities">
            <h3 className="detail-column-title">
              RoBERTa probability distribution
            </h3>
            {sortedProbabilities.map(({ name, color, probability }) => (
              <div key={name} className="prob-item">
                <span className="prob-label">{name}</span>
                <div className="prob-bar-bg">
                  <div
                    className="prob-bar-fill"
                    style={{
                      width: `${(probability * 100).toFixed(1)}%`,
                      backgroundColor: color,
                    }}
                  />
                </div>
                <span className="prob-value">
                  {(probability * 100).toFixed(1)}%
                </span>
              </div>
            ))}
          </section>

          <section aria-label="Separate rule-based analysis">
            <h3 className="detail-column-title">
              Rule-based result: {rule_label}
            </h3>
            {rule_flags.length > 0 ? (
              <ul className="rule-flags-list">
                {rule_flags.map((flag, flagIndex) => (
                  <li key={`${flag}-${flagIndex}`} className="rule-flag-item">
                    {flag}
                  </li>
                ))}
              </ul>
            ) : (
              <p className="no-flags">No heuristic flags detected.</p>
            )}
          </section>
        </div>
      </div>
    </article>
  );
}
