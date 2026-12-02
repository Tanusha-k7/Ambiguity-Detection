import { LABELS } from "../constants/labels";

export default function LabelGuide() {
  return (
    <section className="label-guide label-guide-page" id="label-guide">
      <header className="page-intro">
        <p className="eyebrow">Classification reference</p>
        <h1 className="page-title">Six labels, clearly explained</h1>
        <p className="page-description">
          These examples illustrate each category. They are not predictions;
          only the analysis pages return model results.
        </p>
      </header>
      <div className="label-guide-grid">
        {LABELS.map((label) => (
          <article key={label.name} className="label-card">
            <span
              className="label-dot"
              style={{ backgroundColor: label.color }}
              aria-hidden="true"
            />
            <div className="label-card-content">
              <h2
                className="label-card-name"
                style={{ color: label.textColor }}
              >
                {label.id + 1}. {label.name}
              </h2>
              <p className="label-card-desc">{label.description}</p>
              <div className="label-example">
                <span className="label-example-title">Illustrative example</span>
                <blockquote>{label.example}</blockquote>
                <p>{label.note}</p>
              </div>
            </div>
          </article>
        ))}
      </div>
    </section>
  );
}
