import { useRef, useState } from "react";

export default function FileUpload({ file, onFileSelect, isAnalyzing }) {
  const [dragOver, setDragOver] = useState(false);
  const inputRef = useRef(null);
  const zoneClasses = [
    "upload-zone",
    dragOver && "drag-over",
    file && "has-file",
  ]
    .filter(Boolean)
    .join(" ");

  const handleChange = (event) => {
    const selectedFile = event.target.files?.[0];
    if (selectedFile) onFileSelect(selectedFile);
    event.target.value = "";
  };

  return (
    <section className="upload-section" aria-label="Upload an SRS document">
      <label
        className={zoneClasses}
        htmlFor="file-upload-input"
        onDragOver={(event) => {
          event.preventDefault();
          setDragOver(true);
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={(event) => {
          event.preventDefault();
          setDragOver(false);
          const droppedFile = event.dataTransfer.files?.[0];
          if (droppedFile && !isAnalyzing) onFileSelect(droppedFile);
        }}
      >
        <input
          ref={inputRef}
          type="file"
          accept=".txt,.pdf,text/plain,application/pdf"
          onChange={handleChange}
          id="file-upload-input"
          disabled={isAnalyzing}
        />
        <span className="upload-icon" aria-hidden="true">
          {file ? "✓" : "↑"}
        </span>
        <span className="upload-text">
          {file ? file.name : "Drop a document here or browse files"}
        </span>
        <span className="upload-hint">Plain text or PDF (.txt, .pdf)</span>
      </label>

      {file && (
        <div className="file-info">
          <span className="file-name">{file.name}</span>
          <button
            type="button"
            className="file-clear"
            onClick={() => onFileSelect(null)}
            disabled={isAnalyzing}
          >
            Remove
          </button>
        </div>
      )}
    </section>
  );
}
