// Corrective RAG (CRAG) & Self-RAG Frontend Client
document.addEventListener("DOMContentLoaded", () => {
  const chatMessages = document.getElementById("chat-messages");
  const queryForm = document.getElementById("query-form");
  const queryInput = document.getElementById("query-input");
  const sendBtn = document.getElementById("send-btn");
  const statChunks = document.getElementById("stat-chunks");

  // 1. Fetch system information
  async function loadSystemStats() {
    try {
      const res = await fetch("/api/info");
      if (!res.ok) throw new Error("Failed to fetch info");
      const data = await res.json();
      if (statChunks) {
        statChunks.innerHTML = `<span class="engine-dot amber"></span> ${data.total_chunks} Chunks`;
      }
    } catch (err) {
      console.warn("Could not load stats:", err);
    }
  }
  loadSystemStats();

  // 2. Clickable query chips
  document.querySelectorAll(".query-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      const query = chip.getAttribute("data-query");
      queryInput.value = query;
      queryForm.dispatchEvent(new Event("submit"));
    });
  });

  // 3. Smooth auto-scroll
  function scrollToBottom() {
    window.scrollTo({
      top: document.body.scrollHeight,
      behavior: "smooth"
    });
  }

  // 4. Form submission handler
  queryForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const question = queryInput.value.trim();
    if (!question) return;

    // Render User Message
    appendUserMessage(question);
    queryInput.value = "";
    queryInput.disabled = true;
    sendBtn.disabled = true;

    // Render Loading State
    const loadingId = appendLoadingMessage();
    scrollToBottom();

    try {
      const startTime = performance.now();
      const res = await fetch("/api/query", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question })
      });

      if (!res.ok) {
        const errorData = await res.json().catch(() => ({ detail: "Unknown server error" }));
        throw new Error(errorData.detail || `Server error: ${res.status}`);
      }

      const data = await res.json();
      const latencyMs = Math.round(performance.now() - startTime);

      removeMessage(loadingId);
      appendAssistantResponse(data, latencyMs);
    } catch (err) {
      removeMessage(loadingId);
      appendErrorMessage(err.message);
    } finally {
      queryInput.disabled = false;
      sendBtn.disabled = false;
      queryInput.focus();
      scrollToBottom();
    }
  });

  function appendUserMessage(text) {
    const msgDiv = document.createElement("div");
    msgDiv.className = "message user";
    msgDiv.innerHTML = `
      <div class="message-content">
        ${escapeHtml(text)}
      </div>
    `;
    chatMessages.appendChild(msgDiv);
  }

  function appendLoadingMessage() {
    const id = "loading-" + Date.now();
    const msgDiv = document.createElement("div");
    msgDiv.id = id;
    msgDiv.className = "message assistant";
    msgDiv.innerHTML = `
      <div class="message-header">
        <span class="role-badge">Self-Correcting Evaluation Loop Running</span>
        <span class="time-label"><span class="spinner"></span></span>
      </div>
      <div class="message-content">
        <p style="color: var(--text-muted); font-style: italic;">
          1. Grading document relevance &bull; 2. Testing self-correction trigger &bull; 3. Auditing output for hallucination...
        </p>
      </div>
    `;
    chatMessages.appendChild(msgDiv);
    return id;
  }

  function removeMessage(id) {
    const elem = document.getElementById(id);
    if (elem) elem.remove();
  }

  function appendErrorMessage(errorMsg) {
    const msgDiv = document.createElement("div");
    msgDiv.className = "message assistant";
    msgDiv.innerHTML = `
      <div class="message-header">
        <span class="role-badge" style="color: #ef4444;">Pipeline Error</span>
      </div>
      <div class="message-content" style="border-color: rgba(239, 68, 68, 0.4);">
        <p style="color: #fca5a5;">${escapeHtml(errorMsg)}</p>
      </div>
    `;
    chatMessages.appendChild(msgDiv);
  }

  function appendAssistantResponse(data, latencyMs) {
    const msgDiv = document.createElement("div");
    msgDiv.className = "message assistant";

    // Verdict Badge styling
    let verdictClass = "badge-passed";
    if (data.audit_verdict.includes("WARNING")) verdictClass = "badge-warning";
    if (data.audit_verdict.includes("FAILED")) verdictClass = "badge-fail";

    const faithfulnessPct = Math.round(data.faithfulness_score * 100);
    const relevancePct = Math.round(data.relevance_score * 100);

    // Self-Correction Callout (if Query Rewriter was triggered)
    let rewriteHtml = "";
    if (data.correction_triggered) {
      rewriteHtml = `
        <div class="rewrite-callout">
          <div class="rewrite-title">🔄 Self-Correction Triggered: Query Reformulated</div>
          <div><strong>Rewritten Search Query:</strong> <span class="rewrite-query-text">"${escapeHtml(data.active_query)}"</span></div>
          <div style="margin-top: 4px; color: var(--text-secondary); font-size: 11.5px;">Strategy: ${escapeHtml(data.rewrite_strategy)}</div>
        </div>
      `;
    }

    // Graded Documents Cards
    const gradedDocsHtml = data.graded_documents.map((doc, idx) => {
      const isRelevant = doc.grade === "RELEVANT";
      const tagClass = isRelevant ? "tag-grade-relevant" : "tag-grade-irrelevant";
      const confPct = Math.round(doc.confidence * 100);

      let factsSnippet = "";
      if (doc.refined_facts) {
        factsSnippet = `
          <div class="doc-refined-facts">
            <strong>Refined Facts:</strong> ${escapeHtml(doc.refined_facts)}
          </div>
        `;
      }

      return `
        <div class="graded-doc-card">
          <div class="doc-card-header">
            <span class="doc-source">#${idx + 1} &bull; ${escapeHtml(doc.source)}</span>
            <div class="doc-badges">
              <span class="${tagClass}">${escapeHtml(doc.grade)} (${confPct}%)</span>
            </div>
          </div>
          <div class="doc-eval-reason">${escapeHtml(doc.reasoning)}</div>
          ${factsSnippet}
        </div>
      `;
    }).join("");

    // Formatted Answer
    const formattedAnswer = renderMarkdown(data.answer);

    msgDiv.innerHTML = `
      <div class="message-header">
        <span class="role-badge">Corrective RAG Audited Output</span>
        <span class="time-label">${latencyMs}ms</span>
      </div>
      <div class="message-content">
        <!-- Self-RAG Audit Banner -->
        <div class="audit-banner">
          <div class="audit-banner-header">
            <div class="audit-metrics-row">
              <span class="metric-badge ${verdictClass}">Audit: ${escapeHtml(data.audit_verdict)}</span>
              <span class="metric-badge badge-stat">Faithfulness: ${faithfulnessPct}%</span>
              <span class="metric-badge badge-stat">Question Relevance: ${relevancePct}%</span>
              <span class="metric-badge badge-stat">${data.relevant_count} Relevant / ${data.irrelevant_count} Irrelevant</span>
            </div>
          </div>
          <div class="audit-explanation">
            <strong>Auditor Assessment:</strong> ${escapeHtml(data.audit_explanation)}
          </div>
        </div>

        ${rewriteHtml}

        <!-- Grounded Answer Body -->
        <div class="answer-body">
          ${formattedAnswer}
        </div>

        <!-- Collapsible Evaluator Inspector -->
        <div class="inspector-accordion">
          <div class="accordion-header" onclick="this.nextElementSibling.classList.toggle('hidden');">
            <span>🔍 Document Grader & Noise Refinement Details (${data.graded_documents.length} Chunks Evaluated)</span>
            <span style="font-size: 11px; color: var(--text-muted);">Toggle Provenance ▾</span>
          </div>
          <div class="graded-docs-grid hidden">
            ${gradedDocsHtml}
          </div>
        </div>
      </div>
    `;
    chatMessages.appendChild(msgDiv);
  }

  function renderMarkdown(text) {
    if (!text) return "";
    let s = escapeHtml(text);

    // Code blocks
    s = s.replace(/```([a-z]*)\n([\s\S]*?)```/gi, (match, lang, code) => {
      return `<pre style="background: #080c14; padding: 10px; border-radius: 6px; border: 1px solid var(--border-subtle); overflow-x: auto; margin: 8px 0;"><code class="language-${lang}">${code}</code></pre>`;
    });

    // Inline code `code`
    s = s.replace(/`([^`]+)`/g, '<code style="background: rgba(255,255,255,0.08); padding: 2px 6px; border-radius: 4px; font-family: var(--font-mono); font-size: 12px;">$1</code>');

    // Bold **text**
    s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");

    // Italics *text*
    s = s.replace(/\*([^*]+)\*/g, "<em>$1</em>");

    // Markdown tables parsing
    s = parseMarkdownTables(s);

    // Bracketed citations [Doc 1], [Doc 2]
    s = s.replace(/\[Doc\s+(\d+)\]/gi, (match) => {
      return `<span style="background: rgba(16, 185, 129, 0.2); color: #34d399; padding: 2px 6px; border-radius: 4px; font-weight: 600; font-family: var(--font-mono); font-size: 12px;">${match}</span>`;
    });

    // Paragraphs
    const paragraphs = s
      .split(/\n\n+/)
      .map((p) => {
        p = p.trim();
        if (p.startsWith("<table") || p.startsWith("<pre")) return p;
        return `<p>${p.replace(/\n/g, "<br>")}</p>`;
      })
      .join("");

    return paragraphs;
  }

  function parseMarkdownTables(text) {
    const tableRegex = /((?:\|[^\n]+\|(?:\r?\n|$))+)/g;
    return text.replace(tableRegex, (match) => {
      const lines = match.trim().split("\n").map(l => l.trim()).filter(Boolean);
      if (lines.length < 2) return match;

      // Extract header
      const headers = lines[0].split("|").slice(1, -1).map(h => h.trim());
      // Check if line 1 is separator (---|---)
      if (!lines[1].includes("---")) return match;

      let html = '<table><thead><tr>';
      headers.forEach(h => {
        html += `<th>${h}</th>`;
      });
      html += '</tr></thead><tbody>';

      // Rows
      for (let i = 2; i < lines.length; i++) {
        const cells = lines[i].split("|").slice(1, -1).map(c => c.trim());
        html += '<tr>';
        cells.forEach(c => {
          html += `<td>${c}</td>`;
        });
        html += '</tr>';
      }
      html += '</tbody></table>';
      return html;
    });
  }

  function escapeHtml(str) {
    if (!str) return "";
    return str
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#039;");
  }
});
