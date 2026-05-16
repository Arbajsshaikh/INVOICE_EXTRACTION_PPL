import { useState, useRef, useCallback, useEffect } from "react";

// ─── Constants ───────────────────────────────────────────────────────────────
const GROQ_VISION_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct";
const GROQ_TEXT_MODEL   = "llama-3.3-70b-versatile";
const CONCURRENCY       = 3;

const OLLAMA_MODELS = [
  { id: "llava:latest",          label: "LLaVA (vision + text)",    vision: true  },
  { id: "llava:13b",             label: "LLaVA 13B (better vision)",vision: true  },
  { id: "minicpm-v:latest",      label: "MiniCPM-V (vision)",       vision: true  },
  { id: "llama3.2-vision:latest",label: "Llama 3.2 Vision",         vision: true  },
  { id: "llama3.1:latest",       label: "Llama 3.1 (text only)",    vision: false },
  { id: "mistral:latest",        label: "Mistral (text only)",      vision: false },
  { id: "qwen2.5:latest",        label: "Qwen 2.5 (text only)",     vision: false },
];

const EXTRACT_SYSTEM = `You are an expert invoice data extraction AI. Given an invoice (image or text), extract ALL possible fields.
Return ONLY valid JSON — no markdown fences, no explanation.

Schema:
{
  "invoice_number": "string or null",
  "vendor_name": "string or null",
  "vendor_address": "string or null",
  "vendor_gstin": "string or null",
  "vendor_phone": "string or null",
  "vendor_email": "string or null",
  "vendor_bank": "string or null",
  "client_name": "string or null",
  "client_address": "string or null",
  "client_gstin": "string or null",
  "invoice_date": "YYYY-MM-DD or null",
  "due_date": "YYYY-MM-DD or null",
  "currency": "INR",
  "line_items": [{"description":"string","quantity":number,"unit_price":number,"total":number,"hsn_code":"string or null"}],
  "subtotal": number or 0,
  "discount": number or 0,
  "tax_rate": number or 0,
  "tax_amount": number or 0,
  "tax_type": "GST|IGST|VAT|None",
  "total_amount": number or 0,
  "amount_in_words": "string or null",
  "payment_terms": "string or null",
  "overdue_amount": number or 0,
  "is_urgent": false,
  "po_number": "string or null",
  "category": "medicines|supplies|services|raw_materials|testing|equipment|other",
  "flags": ["array of issues found"],
  "confidence_score": 0.0
}`;

const ANALYTICS_SYSTEM = `You are a senior finance AI analyst. You have access to a full invoice database.
Answer questions concisely with exact numbers. Always sum/filter/group correctly.
Format currency as ₹X,XX,XXX. Use bullet points for lists. Be precise.`;

// ─── Utility helpers ──────────────────────────────────────────────────────────
function fileToBase64(file) {
  return new Promise((res, rej) => {
    const r = new FileReader();
    r.onload = () => res(r.result.split(",")[1]);
    r.onerror = () => rej(new Error("File read failed"));
    r.readAsDataURL(file);
  });
}

function getMediaType(file) {
  const ext = file.name.split(".").pop().toLowerCase();
  const map = { pdf:"application/pdf", png:"image/png", jpg:"image/jpeg", jpeg:"image/jpeg", webp:"image/webp", gif:"image/gif", tiff:"image/tiff", bmp:"image/png" };
  return map[ext] || file.type || "image/jpeg";
}

function isImageFile(file) {
  return /\.(png|jpg|jpeg|webp|gif|bmp|tiff)$/i.test(file.name);
}
function isPdfFile(file) { return /\.pdf$/i.test(file.name); }
function isTextFile(file) { return /\.(txt|csv|json|invoice|inv)$/i.test(file.name); }

function fmt(n) {
  if (!n && n !== 0) return "—";
  return "₹" + Number(n).toLocaleString("en-IN");
}

function chunk(arr, size) {
  const out = [];
  for (let i = 0; i < arr.length; i += size) out.push(arr.slice(i, i + size));
  return out;
}

const STATUS_STYLE = {
  approved:   { bg: "#d1fae5", color: "#065f46", dot: "#10b981" },
  flagged:    { bg: "#fee2e2", color: "#991b1b", dot: "#ef4444" },
  pending:    { bg: "#fef3c7", color: "#92400e", dot: "#f59e0b" },
  processing: { bg: "#dbeafe", color: "#1e40af", dot: "#3b82f6" },
  queued:     { bg: "#f3f4f6", color: "#6b7280", dot: "#9ca3af" },
  error:      { bg: "#fce7f3", color: "#9d174d", dot: "#ec4899" },
};

// ─── Main Component ───────────────────────────────────────────────────────────
export default function App() {
  const [provider, setProvider]       = useState("groq");   // "groq" | "ollama"
  const [apiKey, setApiKey]           = useState("");
  const [ollamaUrl, setOllamaUrl]     = useState("http://localhost:11434");
  const [ollamaModel, setOllamaModel] = useState("llava:latest");
  const [ollamaStatus, setOllamaStatus] = useState("idle"); // "idle"|"ok"|"error"|"checking"
  const [invoices, setInvoices]       = useState([]);
  const [activeTab, setActiveTab]     = useState("upload");
  const [selected, setSelected]       = useState(null);
  const [globalQ, setGlobalQ]         = useState("");
  const [globalChat, setGlobalChat]   = useState([]);
  const [globalLoading, setGlobalLoading] = useState(false);
  const [invChat, setInvChat]         = useState([]);
  const [invChatInput, setInvChatInput] = useState("");
  const [invChatLoading, setInvChatLoading] = useState(false);
  const [processing, setProcessing]   = useState(false);
  const [progress, setProgress]       = useState({ done: 0, total: 0, current: "" });
  const [filter, setFilter]           = useState("all");
  const [search, setSearch]           = useState("");
  const [sortBy, setSortBy]           = useState("date_processed");
  const [dragging, setDragging]       = useState(false);
  const fileRef  = useRef();
  const folderRef = useRef();
  const chatEndRef = useRef();
  const invChatEndRef = useRef();
  const abortRef = useRef(false);

  useEffect(() => { chatEndRef.current?.scrollIntoView({ behavior: "smooth" }); }, [globalChat]);
  useEffect(() => { invChatEndRef.current?.scrollIntoView({ behavior: "smooth" }); }, [invChat]);

  // ── Ollama health check ───────────────────────────────────────────────────
  const checkOllama = useCallback(async () => {
    setOllamaStatus("checking");
    try {
      const r = await fetch(`${ollamaUrl}/api/tags`, { signal: AbortSignal.timeout(4000) });
      setOllamaStatus(r.ok ? "ok" : "error");
    } catch { setOllamaStatus("error"); }
  }, [ollamaUrl]);

  // ── Unified LLM caller ────────────────────────────────────────────────────
  const callLLM = useCallback(async (messages, system, useVision = false) => {
    if (provider === "groq") {
      const model = useVision ? GROQ_VISION_MODEL : GROQ_TEXT_MODEL;
      const res = await fetch("https://api.groq.com/openai/v1/chat/completions", {
        method: "POST",
        headers: { "Content-Type": "application/json", Authorization: `Bearer ${apiKey}` },
        body: JSON.stringify({ model, messages: [{ role: "system", content: system }, ...messages], temperature: 0.05, max_tokens: 2048 }),
      });
      if (!res.ok) { const e = await res.json().catch(() => ({})); throw new Error(e?.error?.message || `HTTP ${res.status}`); }
      const d = await res.json();
      return d.choices[0].message.content.trim();
    } else {
      // Ollama — OpenAI-compatible endpoint
      const selectedMeta = OLLAMA_MODELS.find(m => m.id === ollamaModel) || OLLAMA_MODELS[0];
      const canVision = selectedMeta.vision;

      // If vision needed but model can't, strip images from content
      const safeMessages = messages.map(m => {
        if (!canVision && Array.isArray(m.content)) {
          return { ...m, content: m.content.filter(c => c.type === "text").map(c => c.text).join("\n") };
        }
        // Ollama uses "images" array separately for some models — use OpenAI format for compatibility
        return m;
      });

      const res = await fetch(`${ollamaUrl}/v1/chat/completions`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model: ollamaModel, messages: [{ role: "system", content: system }, ...safeMessages], temperature: 0.05, stream: false }),
      });
      if (!res.ok) { const e = await res.json().catch(() => ({})); throw new Error(e?.error?.message || `Ollama HTTP ${res.status} — is it running?`); }
      const d = await res.json();
      return (d.choices?.[0]?.message?.content || d.message?.content || "").trim();
    }
  }, [provider, apiKey, ollamaUrl, ollamaModel]);

  // ── Extract one invoice ───────────────────────────────────────────────────
  const extractOne = useCallback(async (file) => {
    let content;
    const useVision = isImageFile(file) || isPdfFile(file);

    if (useVision) {
      const b64 = await fileToBase64(file);
      const mt  = getMediaType(file);
      if (isPdfFile(file)) {
        content = [
          { type: "text", text: "Extract all invoice data from this PDF document. Return JSON only." },
          { type: "image_url", image_url: { url: `data:${mt};base64,${b64}` } },
        ];
      } else {
        content = [
          { type: "text", text: "Extract all invoice data from this invoice image. Return JSON only." },
          { type: "image_url", image_url: { url: `data:${mt};base64,${b64}` } },
        ];
      }
    } else {
      const text = await file.text();
      content = `Extract all invoice data from this text. Return JSON only.\n\n${text}`;
    }

    const raw = await callLLM(
      [{ role: "user", content }],
      EXTRACT_SYSTEM,
      useVision
    );

    let parsed;
    try {
      const clean = raw.replace(/```json|```/g, "").trim();
      parsed = JSON.parse(clean);
    } catch {
      parsed = { error: "Parse failed", confidence_score: 0, total_amount: 0, flags: ["JSON parse error"] };
    }

    const flags = Array.isArray(parsed.flags) ? [...parsed.flags] : [];
    if (!parsed.vendor_name) flags.push("Missing vendor name");
    if (!parsed.total_amount) flags.push("Total amount not found");
    if (!parsed.invoice_date) flags.push("Invoice date missing");
    if (parsed.overdue_amount > 0) flags.push(`Overdue: ${fmt(parsed.overdue_amount)}`);
    if (parsed.is_urgent) flags.push("URGENT payment");

    const status = parsed.error ? "error"
      : flags.length >= 3 ? "flagged"
      : parsed.confidence_score >= 0.75 ? "approved"
      : "pending";

    // Store base64 preview for images
    let preview = null;
    if (isImageFile(file)) {
      preview = `data:${getMediaType(file)};base64,${await fileToBase64(file)}`;
    }

    return {
      id: file.name,
      file_name: file.name,
      file_type: isImageFile(file) ? "image" : isPdfFile(file) ? "pdf" : "text",
      raw_text: isTextFile(file) ? await file.text().catch(() => "") : "",
      preview,
      extracted: parsed,
      flags,
      status,
      processed_at: new Date().toISOString(),
    };
  }, [callLLM]);

  // ── Process files in batches ──────────────────────────────────────────────
  const processFiles = useCallback(async (files) => {
    if (!apiKey.trim() && provider === "groq") return alert("Enter your Groq API key first (top-right).");
    if (provider === "ollama" && ollamaStatus !== "ok") {
      const go = window.confirm("Ollama connection not verified. Try anyway?");
      if (!go) return;
    }
    if (!files.length) return;

    abortRef.current = false;
    setProcessing(true);
    setProgress({ done: 0, total: files.length, current: "" });
    setActiveTab("results");

    const batches = chunk(files, CONCURRENCY);
    let done = 0;

    for (const batch of batches) {
      if (abortRef.current) break;
      await Promise.all(batch.map(async (file) => {
        if (abortRef.current) return;
        setProgress(p => ({ ...p, current: file.name }));
        try {
          const inv = await extractOne(file);
          setInvoices(prev => {
            const idx = prev.findIndex(p => p.id === inv.id);
            return idx >= 0 ? prev.map((p, i) => i === idx ? inv : p) : [...prev, inv];
          });
        } catch (e) {
          setInvoices(prev => [...prev, {
            id: file.name, file_name: file.name, file_type: "error",
            extracted: { total_amount: 0, vendor_name: file.name }, flags: [e.message],
            status: "error", processed_at: new Date().toISOString(),
          }]);
        }
        done++;
        setProgress(p => ({ ...p, done }));
      }));
    }

    setProcessing(false);
    setProgress(p => ({ ...p, current: "" }));
  }, [apiKey, extractOne]);

  const handleFiles = (rawFiles) => {
    const supported = [...rawFiles].filter(f =>
      isImageFile(f) || isPdfFile(f) || isTextFile(f)
    );
    if (!supported.length) return alert("No supported files found. Use PNG, JPG, PDF, or TXT.");
    processFiles(supported);
  };

  // ── Global AI chat (cross-invoice intelligence) ───────────────────────────
  const askGlobal = async () => {
    if (!globalQ.trim() || globalLoading) return;
    const q = globalQ.trim();
    setGlobalQ("");
    setGlobalLoading(true);
    setGlobalChat(prev => [...prev, { role: "user", content: q }]);

    try {
      const db = invoices.map(inv => ({
        file: inv.file_name,
        vendor: inv.extracted?.vendor_name,
        client: inv.extracted?.client_name,
        date: inv.extracted?.invoice_date,
        due_date: inv.extracted?.due_date,
        total: inv.extracted?.total_amount || 0,
        tax: inv.extracted?.tax_amount || 0,
        subtotal: inv.extracted?.subtotal || 0,
        category: inv.extracted?.category,
        status: inv.status,
        flags: inv.flags,
        payment_terms: inv.extracted?.payment_terms,
        overdue: inv.extracted?.overdue_amount || 0,
        line_items: inv.extracted?.line_items || [],
      }));

      const context = `You have ${invoices.length} invoices in the database. Total value: ${fmt(invoices.reduce((s, i) => s + (i.extracted?.total_amount || 0), 0))}.

FULL DATABASE (JSON):
${JSON.stringify(db, null, 2)}

Answer the user's question using this data. Calculate precisely. Name specific invoices/vendors when relevant.`;

      const reply = await callLLM(
        [...globalChat.slice(-6), { role: "user", content: q }],
        ANALYTICS_SYSTEM + "\n\n" + context
      );
      setGlobalChat(prev => [...prev, { role: "assistant", content: reply }]);
    } catch (e) {
      setGlobalChat(prev => [...prev, { role: "assistant", content: "❌ Error: " + e.message }]);
    }
    setGlobalLoading(false);
  };

  // ── Per-invoice chat ──────────────────────────────────────────────────────
  const askInvoice = async () => {
    if (!invChatInput.trim() || !selected || invChatLoading) return;
    const q = invChatInput.trim();
    setInvChatInput("");
    setInvChatLoading(true);
    setInvChat(prev => [...prev, { role: "user", content: q }]);

    try {
      const ctx = `Invoice: ${selected.file_name}
Extracted Data: ${JSON.stringify(selected.extracted, null, 2)}`;
      const reply = await callLLM(
        [...invChat.slice(-6), { role: "user", content: q }],
        `You are a finance analyst. Answer questions about this specific invoice accurately.\n\n${ctx}`
      );
      setInvChat(prev => [...prev, { role: "assistant", content: reply }]);
    } catch (e) {
      setInvChat(prev => [...prev, { role: "assistant", content: "❌ " + e.message }]);
    }
    setInvChatLoading(false);
  };

  // ── Filtered + sorted invoice list ────────────────────────────────────────
  const displayed = invoices
    .filter(inv => filter === "all" || inv.status === filter)
    .filter(inv => {
      if (!search) return true;
      const s = search.toLowerCase();
      return inv.file_name.toLowerCase().includes(s)
        || (inv.extracted?.vendor_name || "").toLowerCase().includes(s)
        || (inv.extracted?.client_name || "").toLowerCase().includes(s)
        || (inv.extracted?.invoice_number || "").toLowerCase().includes(s);
    })
    .sort((a, b) => {
      if (sortBy === "amount_desc") return (b.extracted?.total_amount || 0) - (a.extracted?.total_amount || 0);
      if (sortBy === "amount_asc")  return (a.extracted?.total_amount || 0) - (b.extracted?.total_amount || 0);
      if (sortBy === "vendor")      return (a.extracted?.vendor_name || "").localeCompare(b.extracted?.vendor_name || "");
      if (sortBy === "date")        return (b.extracted?.invoice_date || "").localeCompare(a.extracted?.invoice_date || "");
      return new Date(b.processed_at) - new Date(a.processed_at);
    });

  const totalVal   = invoices.reduce((s, i) => s + (i.extracted?.total_amount || 0), 0);
  const totalTax   = invoices.reduce((s, i) => s + (i.extracted?.tax_amount || 0), 0);
  const flaggedN   = invoices.filter(i => i.status === "flagged").length;
  const approvedN  = invoices.filter(i => i.status === "approved").length;
  const pendingN   = invoices.filter(i => i.status === "pending").length;

  const exportCSV = () => {
    const h = ["File","Vendor","Client","Invoice#","Date","Due Date","Subtotal","Tax","Total","Category","Status","Flags"];
    const rows = invoices.map(i => [
      i.file_name, i.extracted?.vendor_name||"", i.extracted?.client_name||"",
      i.extracted?.invoice_number||"", i.extracted?.invoice_date||"", i.extracted?.due_date||"",
      i.extracted?.subtotal||0, i.extracted?.tax_amount||0, i.extracted?.total_amount||0,
      i.extracted?.category||"", i.status, (i.flags||[]).join("; "),
    ]);
    const csv = [h, ...rows].map(r => r.map(c => `"${c}"`).join(",")).join("\n");
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
    a.download = `invoices_${new Date().toISOString().slice(0,10)}.csv`;
    a.click();
  };

  const SUGGESTIONS = [
    "Total collection from all invoices?",
    "Which vendor has the highest outstanding amount?",
    "List all flagged invoices with reasons",
    "Total GST collected across all invoices",
    "Which invoices are overdue?",
    "Group invoices by category and show totals",
    "Average invoice value per vendor",
    "Which invoices are missing GSTIN?",
  ];

  // ── Render ────────────────────────────────────────────────────────────────
  return (
    <div style={{ fontFamily: "'DM Sans', 'Segoe UI', sans-serif", background: "#0f0f13", minHeight: "100vh", color: "#e2e8f0" }}>
      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');
        *{box-sizing:border-box;margin:0;padding:0;}
        ::-webkit-scrollbar{width:4px;height:4px}
        ::-webkit-scrollbar-track{background:transparent}
        ::-webkit-scrollbar-thumb{background:#334155;border-radius:2px}
        input,textarea,select{font-family:inherit;outline:none;color:inherit;}
        button{font-family:inherit;cursor:pointer;border:none;}
        .card{background:#16161f;border:1px solid #1e2030;border-radius:12px;}
        .card:hover{border-color:#334155;}
        .inv-row{transition:background 0.1s;}
        .inv-row:hover{background:#1a1a27 !important;}
        .inv-row.sel{background:#1a1a27;border-left:2px solid #6366f1 !important;}
        .btn-primary{background:#6366f1;color:#fff;border-radius:8px;padding:8px 16px;font-size:13px;font-weight:500;transition:opacity 0.15s;}
        .btn-primary:hover{opacity:0.85;}
        .btn-ghost{background:transparent;color:#94a3b8;border:1px solid #1e2030;border-radius:8px;padding:7px 14px;font-size:13px;transition:all 0.15s;}
        .btn-ghost:hover{border-color:#334155;color:#e2e8f0;}
        .tab{background:none;color:#64748b;font-size:13px;font-weight:500;padding:10px 18px;border-bottom:2px solid transparent;transition:all 0.15s;}
        .tab.active{color:#6366f1;border-bottom-color:#6366f1;}
        .chip{font-size:11px;font-weight:600;padding:2px 9px;border-radius:20px;display:inline-flex;align-items:center;gap:4px;}
        .stat-card{background:#16161f;border:1px solid #1e2030;border-radius:10px;padding:14px 18px;}
        .mono{font-family:'JetBrains Mono',monospace;}
        input[type=text],input[type=password],textarea,select{
          background:#0f0f13;border:1px solid #1e2030;border-radius:8px;
          padding:8px 12px;font-size:13px;color:#e2e8f0;
        }
        input[type=text]:focus,input[type=password]:focus,textarea:focus{border-color:#6366f1;}
        .progress-bar{height:3px;background:#1e2030;border-radius:2px;overflow:hidden;}
        .progress-fill{height:100%;background:linear-gradient(90deg,#6366f1,#8b5cf6);border-radius:2px;transition:width 0.3s;}
        .drop-zone{border:2px dashed #1e2030;border-radius:16px;transition:all 0.2s;}
        .drop-zone.drag{border-color:#6366f1;background:#6366f110;}
        .msg-user{background:#6366f1;color:#fff;border-radius:16px 16px 4px 16px;padding:10px 14px;max-width:80%;font-size:13px;line-height:1.6;}
        .msg-ai{background:#16161f;border:1px solid #1e2030;border-radius:16px 16px 16px 4px;padding:10px 14px;max-width:85%;font-size:13px;line-height:1.6;white-space:pre-wrap;}
        .file-icon{width:36px;height:36px;border-radius:8px;display:flex;align-items:center;justify-content:center;font-size:16px;flex-shrink:0;}
      `}</style>

      {/* ── TOPBAR ── */}
      <div style={{ background: "#0a0a0e", borderBottom: "1px solid #1e2030", padding: "0 24px", position: "sticky", top: 0, zIndex: 100 }}>
        <div style={{ maxWidth: 1400, margin: "0 auto", display: "flex", alignItems: "center", height: 58, gap: 16 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 10, marginRight: 16 }}>
            <div style={{ width: 32, height: 32, background: "#6366f1", borderRadius: 8, display: "flex", alignItems: "center", justifyContent: "center", fontSize: 16 }}>🧾</div>
            <div>
              <div style={{ fontWeight: 600, fontSize: 14, letterSpacing: "-0.3px" }}>Invoice Intelligence Pro</div>
              <div style={{ fontSize: 10, color: "#475569", fontFamily: "monospace" }}>
                {provider === "groq" ? "Groq Cloud · Vision · Bulk · AI Analytics" : "Ollama Local · Privacy-first · Offline"}
              </div>
            </div>
          </div>
          <div style={{ flex: 1 }} />
          {invoices.length > 0 && (
            <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
              {[
                { label: fmt(totalVal), sub: "Total", color: "#10b981" },
                { label: approvedN, sub: "Approved", color: "#10b981" },
                { label: flaggedN, sub: "Flagged", color: "#ef4444" },
                { label: pendingN, sub: "Pending", color: "#f59e0b" },
              ].map(s => (
                <div key={s.sub} style={{ background: "#16161f", border: "1px solid #1e2030", borderRadius: 8, padding: "4px 12px", textAlign: "center" }}>
                  <div style={{ fontSize: 13, fontWeight: 700, color: s.color, fontFamily: "monospace" }}>{s.label}</div>
                  <div style={{ fontSize: 10, color: "#475569" }}>{s.sub}</div>
                </div>
              ))}
            </div>
          )}
          <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
            {/* Provider toggle */}
            <div style={{ display: "flex", background: "#16161f", border: "1px solid #1e2030", borderRadius: 8, overflow: "hidden" }}>
              {[{ id: "groq", label: "☁ Groq" }, { id: "ollama", label: "🦙 Ollama" }].map(p => (
                <button key={p.id} onClick={() => setProvider(p.id)} style={{
                  padding: "7px 14px", fontSize: 12, fontWeight: 600, border: "none",
                  background: provider === p.id ? "#6366f1" : "transparent",
                  color: provider === p.id ? "#fff" : "#64748b",
                  transition: "all 0.15s",
                }}>{p.label}</button>
              ))}
            </div>

            {provider === "groq" ? (
              <input type="password" placeholder="gsk_... Groq API Key" value={apiKey} onChange={e => setApiKey(e.target.value)} style={{ width: 210 }} />
            ) : (
              <>
                <input type="text" placeholder="http://localhost:11434" value={ollamaUrl} onChange={e => setOllamaUrl(e.target.value)} style={{ width: 180 }} />
                <select value={ollamaModel} onChange={e => setOllamaModel(e.target.value)} style={{ fontSize: 12, padding: "7px 10px" }}>
                  {OLLAMA_MODELS.map(m => <option key={m.id} value={m.id}>{m.label}</option>)}
                </select>
                <button onClick={checkOllama} style={{
                  padding: "7px 12px", fontSize: 12, borderRadius: 8, border: "1px solid #1e2030",
                  background: ollamaStatus === "ok" ? "#10b98120" : ollamaStatus === "error" ? "#ef444420" : "#16161f",
                  color: ollamaStatus === "ok" ? "#10b981" : ollamaStatus === "error" ? "#ef4444" : "#94a3b8",
                }}>
                  {ollamaStatus === "checking" ? "…" : ollamaStatus === "ok" ? "✓ Connected" : ollamaStatus === "error" ? "✗ Offline" : "Test"}
                </button>
              </>
            )}
            {invoices.length > 0 && <button className="btn-ghost" onClick={exportCSV} style={{ fontSize: 12 }}>⬇ CSV</button>}
          </div>
        </div>
      </div>

      {/* ── TABS ── */}
      <div style={{ background: "#0a0a0e", borderBottom: "1px solid #1e2030", padding: "0 24px" }}>
        <div style={{ maxWidth: 1400, margin: "0 auto", display: "flex" }}>
          {[
            { id: "upload", label: "📂 Upload" },
            { id: "results", label: `📋 Invoices${invoices.length ? ` (${invoices.length})` : ""}` },
            { id: "analytics", label: "🧠 AI Analytics" },
          ].map(t => (
            <button key={t.id} className={`tab ${activeTab === t.id ? "active" : ""}`} onClick={() => setActiveTab(t.id)}>{t.label}</button>
          ))}
        </div>
      </div>

      <div style={{ maxWidth: 1400, margin: "0 auto", padding: "24px" }}>

        {/* ════════ UPLOAD TAB ════════ */}
        {activeTab === "upload" && (
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 20 }}>
            {/* Drop zone */}
            <div
              className={`drop-zone ${dragging ? "drag" : ""}`}
              style={{ padding: "3rem 2rem", textAlign: "center", cursor: "pointer" }}
              onClick={() => fileRef.current?.click()}
              onDragOver={e => { e.preventDefault(); setDragging(true); }}
              onDragLeave={() => setDragging(false)}
              onDrop={e => { e.preventDefault(); setDragging(false); handleFiles(e.dataTransfer.files); }}
            >
              <div style={{ fontSize: 52, marginBottom: 16 }}>🗂️</div>
              <div style={{ fontWeight: 600, fontSize: 18, marginBottom: 8 }}>Drop your invoice files here</div>
              <div style={{ color: "#64748b", fontSize: 14, lineHeight: 1.7, marginBottom: 20 }}>
                Supports: <span style={{ color: "#6366f1" }}>PNG · JPG · PDF · TXT · CSV</span><br />
                Drag a full folder of 100+ invoices — processed {CONCURRENCY} at a time in parallel
              </div>
              <div style={{ display: "flex", gap: 10, justifyContent: "center" }}>
                <button className="btn-primary" style={{ fontSize: 14 }}>Select Files</button>
                <button className="btn-ghost" onClick={e => { e.stopPropagation(); folderRef.current?.click(); }}>📁 Select Folder</button>
              </div>
              {provider === "ollama" && (() => {
                const meta = OLLAMA_MODELS.find(m => m.id === ollamaModel);
                return !meta?.vision ? (
                  <div style={{ marginTop: 14, fontSize: 12, color: "#f59e0b", background: "#f59e0b15", borderRadius: 8, padding: "8px 14px" }}>
                    ⚠ <strong>{ollamaModel}</strong> is text-only. Images/PDFs will have text extracted only. Switch to a vision model (LLaVA, MiniCPM-V) for full image reading.
                  </div>
                ) : (
                  <div style={{ marginTop: 14, fontSize: 12, color: "#10b981", background: "#10b98115", borderRadius: 8, padding: "8px 14px" }}>
                    ✓ <strong>{ollamaModel}</strong> supports vision — images & PDFs will be read locally, no data leaves your machine.
                  </div>
                );
              })()}
              <input ref={fileRef} type="file" multiple accept=".png,.jpg,.jpeg,.pdf,.txt,.csv,.webp,.tiff,.bmp" style={{ display: "none" }} onChange={e => handleFiles(e.target.files)} />
              <input ref={folderRef} type="file" multiple webkitdirectory="" style={{ display: "none" }} onChange={e => handleFiles(e.target.files)} />
            </div>

            {/* Features */}
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12, alignContent: "start" }}>
              {[
                { icon: "🖼️", title: "Image Invoices", desc: "JPG, PNG, WebP, TIFF — Groq Vision reads them like a human accountant" },
                { icon: "📄", title: "PDF Processing", desc: "Multi-page PDFs sent directly to vision model for accurate extraction" },
                { icon: "⚡", title: "Parallel Bulk", desc: `Processes ${CONCURRENCY} invoices simultaneously — 100 files in minutes` },
                { icon: "🧠", title: "Cross-Invoice AI", desc: "Ask questions across ALL invoices: totals, vendor analysis, anomalies" },
                { icon: "⚠️", title: "Auto Flag", desc: "Missing fields, overdue, duplicates, urgent payments auto-detected" },
                { icon: "💬", title: "Per-Invoice Chat", desc: "Deep-dive into any single invoice with natural language Q&A" },
              ].map(f => (
                <div key={f.title} className="card" style={{ padding: "14px 16px" }}>
                  <div style={{ fontSize: 22, marginBottom: 6 }}>{f.icon}</div>
                  <div style={{ fontWeight: 600, fontSize: 13, marginBottom: 4 }}>{f.title}</div>
                  <div style={{ fontSize: 12, color: "#64748b", lineHeight: 1.5 }}>{f.desc}</div>
                </div>
              ))}
            </div>

            {/* Progress */}
            {processing && (
              <div style={{ gridColumn: "1/-1" }} className="card" style={{ padding: "20px 24px" }}>
                <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 10 }}>
                  <div style={{ fontWeight: 500, fontSize: 14 }}>
                    🔄 Processing <span className="mono" style={{ color: "#6366f1" }}>{progress.current}</span>
                  </div>
                  <div className="mono" style={{ color: "#94a3b8", fontSize: 13 }}>{progress.done} / {progress.total}</div>
                </div>
                <div className="progress-bar">
                  <div className="progress-fill" style={{ width: `${progress.total ? (progress.done / progress.total) * 100 : 0}%` }} />
                </div>
                <div style={{ fontSize: 12, color: "#475569", marginTop: 8 }}>
                  Estimated: ~{Math.max(0, Math.ceil((progress.total - progress.done) / CONCURRENCY * 4))}s remaining
                </div>
                <button onClick={() => { abortRef.current = true; setProcessing(false); }} style={{ marginTop: 10, background: "#ef444420", color: "#ef4444", border: "1px solid #ef444440", borderRadius: 6, padding: "4px 12px", fontSize: 12 }}>
                  Stop Processing
                </button>
              </div>
            )}
          </div>
        )}

        {/* ════════ RESULTS TAB ════════ */}
        {activeTab === "results" && (
          <div style={{ display: "grid", gridTemplateColumns: selected ? "420px 1fr" : "1fr", gap: 20, height: "calc(100vh - 160px)" }}>

            {/* Invoice List */}
            <div style={{ display: "flex", flexDirection: "column", gap: 12, overflow: "hidden" }}>
              {/* Toolbar */}
              <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                <input type="text" placeholder="Search vendor, file, invoice#..." value={search} onChange={e => setSearch(e.target.value)} style={{ flex: 1, minWidth: 160 }} />
                <select value={filter} onChange={e => setFilter(e.target.value)} style={{ borderRadius: 8, fontSize: 13, padding: "7px 10px" }}>
                  <option value="all">All</option>
                  <option value="approved">Approved</option>
                  <option value="flagged">Flagged</option>
                  <option value="pending">Pending</option>
                  <option value="error">Errors</option>
                </select>
                <select value={sortBy} onChange={e => setSortBy(e.target.value)} style={{ borderRadius: 8, fontSize: 13, padding: "7px 10px" }}>
                  <option value="date_processed">Latest</option>
                  <option value="amount_desc">Highest Amount</option>
                  <option value="amount_asc">Lowest Amount</option>
                  <option value="vendor">Vendor A-Z</option>
                  <option value="date">Invoice Date</option>
                </select>
              </div>

              {/* Progress bar if running */}
              {processing && (
                <div>
                  <div className="progress-bar"><div className="progress-fill" style={{ width: `${progress.total ? (progress.done / progress.total) * 100 : 0}%` }} /></div>
                  <div style={{ fontSize: 11, color: "#475569", marginTop: 4 }}>{progress.done}/{progress.total} · {progress.current}</div>
                </div>
              )}

              {/* List */}
              <div style={{ flex: 1, overflowY: "auto", display: "flex", flexDirection: "column", gap: 2 }}>
                {displayed.length === 0 && (
                  <div style={{ textAlign: "center", padding: "3rem", color: "#475569" }}>
                    <div style={{ fontSize: 40, marginBottom: 12 }}>📭</div>
                    {invoices.length === 0 ? "No invoices processed yet" : "No invoices match filters"}
                  </div>
                )}
                {displayed.map(inv => {
                  const sc = STATUS_STYLE[inv.status] || STATUS_STYLE.pending;
                  const isSelected = selected?.id === inv.id;
                  const fileIcon = inv.file_type === "image" ? "🖼️" : inv.file_type === "pdf" ? "📄" : "📝";
                  return (
                    <div
                      key={inv.id}
                      className={`inv-row ${isSelected ? "sel" : ""}`}
                      onClick={() => { setSelected(isSelected ? null : inv); setInvChat([]); }}
                      style={{ display: "flex", alignItems: "center", gap: 12, padding: "10px 14px", borderRadius: 8, cursor: "pointer", borderLeft: "2px solid transparent" }}
                    >
                      <div className="file-icon" style={{ background: "#1e2030" }}>{fileIcon}</div>
                      <div style={{ flex: 1, minWidth: 0 }}>
                        <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 2 }}>
                          <span style={{ fontWeight: 600, fontSize: 13, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap", flex: 1 }}>
                            {inv.extracted?.vendor_name || inv.file_name}
                          </span>
                          <span className="chip" style={{ background: sc.bg + "22", color: sc.dot, flexShrink: 0 }}>
                            <span style={{ width: 5, height: 5, borderRadius: "50%", background: sc.dot, display: "inline-block" }} />
                            {inv.status}
                          </span>
                        </div>
                        <div style={{ display: "flex", gap: 12, alignItems: "center" }}>
                          <span className="mono" style={{ fontSize: 13, color: inv.extracted?.total_amount ? "#10b981" : "#475569", fontWeight: 500 }}>
                            {fmt(inv.extracted?.total_amount)}
                          </span>
                          <span style={{ fontSize: 11, color: "#475569" }}>{inv.extracted?.invoice_date || "—"}</span>
                          {inv.flags?.length > 0 && (
                            <span style={{ fontSize: 11, color: "#ef4444" }}>⚠ {inv.flags.length}</span>
                          )}
                        </div>
                        <div style={{ fontSize: 11, color: "#334155", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{inv.file_name}</div>
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>

            {/* Detail Panel */}
            {selected && (
              <div style={{ display: "flex", flexDirection: "column", gap: 16, overflowY: "auto" }}>
                {/* Header */}
                <div className="card" style={{ padding: "16px 20px", display: "flex", gap: 16, alignItems: "flex-start" }}>
                  {selected.preview && (
                    <img src={selected.preview} alt="invoice" style={{ width: 80, height: 100, objectFit: "cover", borderRadius: 8, border: "1px solid #1e2030", flexShrink: 0 }} />
                  )}
                  <div style={{ flex: 1 }}>
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8 }}>
                      <div>
                        <div className="mono" style={{ fontSize: 11, color: "#6366f1", marginBottom: 2 }}>{selected.extracted?.invoice_number || selected.file_name}</div>
                        <div style={{ fontWeight: 700, fontSize: 20 }}>{selected.extracted?.vendor_name || "Unknown Vendor"}</div>
                        {selected.extracted?.client_name && <div style={{ fontSize: 13, color: "#64748b" }}>→ {selected.extracted.client_name}</div>}
                      </div>
                      <div style={{ textAlign: "right" }}>
                        <div className="mono" style={{ fontSize: 24, fontWeight: 700, color: "#10b981" }}>{fmt(selected.extracted?.total_amount)}</div>
                        <div style={{ fontSize: 12, color: "#64748b" }}>Due: {selected.extracted?.due_date || "—"}</div>
                      </div>
                    </div>
                    <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: 8 }}>
                      {[
                        ["Subtotal", fmt(selected.extracted?.subtotal)],
                        ["Tax", fmt(selected.extracted?.tax_amount)],
                        ["Category", selected.extracted?.category],
                        ["Confidence", selected.extracted?.confidence_score != null ? Math.round(selected.extracted.confidence_score * 100) + "%" : "—"],
                      ].map(([k, v]) => (
                        <div key={k} style={{ background: "#0f0f13", borderRadius: 8, padding: "8px 12px" }}>
                          <div style={{ fontSize: 10, color: "#475569", marginBottom: 2 }}>{k}</div>
                          <div style={{ fontSize: 13, fontWeight: 500 }}>{v || "—"}</div>
                        </div>
                      ))}
                    </div>
                  </div>
                  <button onClick={() => setSelected(null)} style={{ background: "#1e2030", color: "#94a3b8", borderRadius: 6, padding: "4px 10px", fontSize: 13, flexShrink: 0 }}>✕</button>
                </div>

                <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 16 }}>
                  {/* Extracted fields */}
                  <div className="card" style={{ padding: "16px" }}>
                    <div style={{ fontSize: 11, fontWeight: 600, color: "#475569", letterSpacing: "0.08em", marginBottom: 12 }}>EXTRACTED DATA</div>
                    <div style={{ display: "flex", flexDirection: "column", gap: 0 }}>
                      {[
                        ["Vendor", selected.extracted?.vendor_name],
                        ["GSTIN", selected.extracted?.vendor_gstin],
                        ["Phone", selected.extracted?.vendor_phone],
                        ["Bank", selected.extracted?.vendor_bank],
                        ["Invoice Date", selected.extracted?.invoice_date],
                        ["Due Date", selected.extracted?.due_date],
                        ["Payment Terms", selected.extracted?.payment_terms],
                        ["PO Number", selected.extracted?.po_number],
                        ["Tax Type", selected.extracted?.tax_type],
                        ["Tax Rate", selected.extracted?.tax_rate ? selected.extracted.tax_rate + "%" : null],
                        ["Overdue", selected.extracted?.overdue_amount > 0 ? fmt(selected.extracted.overdue_amount) : null],
                      ].filter(([,v]) => v).map(([k, v]) => (
                        <div key={k} style={{ display: "flex", justifyContent: "space-between", padding: "6px 0", borderBottom: "1px solid #1e2030", fontSize: 13 }}>
                          <span style={{ color: "#64748b" }}>{k}</span>
                          <span style={{ fontWeight: 500, maxWidth: "60%", textAlign: "right", wordBreak: "break-word" }}>{v}</span>
                        </div>
                      ))}
                    </div>

                    {/* Line items */}
                    {selected.extracted?.line_items?.length > 0 && (
                      <div style={{ marginTop: 12 }}>
                        <div style={{ fontSize: 11, fontWeight: 600, color: "#475569", marginBottom: 8, letterSpacing: "0.08em" }}>LINE ITEMS</div>
                        {selected.extracted.line_items.map((li, i) => (
                          <div key={i} style={{ background: "#0f0f13", borderRadius: 8, padding: "8px 10px", marginBottom: 6 }}>
                            <div style={{ fontSize: 12, fontWeight: 500, marginBottom: 2 }}>{li.description}</div>
                            <div style={{ fontSize: 11, color: "#64748b" }}>
                              {li.quantity} × {fmt(li.unit_price)} = <span style={{ color: "#10b981", fontWeight: 600 }}>{fmt(li.total)}</span>
                              {li.hsn_code && <span style={{ marginLeft: 8, color: "#475569" }}>HSN: {li.hsn_code}</span>}
                            </div>
                          </div>
                        ))}
                      </div>
                    )}

                    {/* Flags */}
                    {selected.flags?.length > 0 && (
                      <div style={{ marginTop: 12 }}>
                        <div style={{ fontSize: 11, fontWeight: 600, color: "#ef4444", marginBottom: 6, letterSpacing: "0.08em" }}>FLAGS</div>
                        {selected.flags.map((f, i) => (
                          <div key={i} style={{ background: "#ef444415", borderRadius: 6, padding: "5px 10px", fontSize: 12, color: "#fca5a5", marginBottom: 4 }}>⚠ {f}</div>
                        ))}
                      </div>
                    )}
                  </div>

                  {/* Per-invoice chat */}
                  <div className="card" style={{ padding: "16px", display: "flex", flexDirection: "column", minHeight: 380 }}>
                    <div style={{ fontSize: 11, fontWeight: 600, color: "#475569", letterSpacing: "0.08em", marginBottom: 12 }}>INVOICE CHAT</div>
                    <div style={{ flex: 1, overflowY: "auto", display: "flex", flexDirection: "column", gap: 8, marginBottom: 10 }}>
                      {invChat.length === 0 && (
                        <div style={{ color: "#334155", fontSize: 12 }}>
                          {["What's the total tax?", "Summarize line items", "Is payment overdue?", "What's the vendor's bank?"].map(q => (
                            <button key={q} onClick={() => setInvChatInput(q)} style={{ display: "block", width: "100%", textAlign: "left", background: "#0f0f13", border: "1px solid #1e2030", borderRadius: 7, padding: "6px 10px", marginBottom: 5, fontSize: 12, color: "#94a3b8" }}>
                              {q} →
                            </button>
                          ))}
                        </div>
                      )}
                      {invChat.map((m, i) => (
                        <div key={i} style={{ display: "flex", justifyContent: m.role === "user" ? "flex-end" : "flex-start" }}>
                          <div className={m.role === "user" ? "msg-user" : "msg-ai"}>{m.content}</div>
                        </div>
                      ))}
                      {invChatLoading && <div className="msg-ai" style={{ alignSelf: "flex-start", color: "#475569" }}>Thinking...</div>}
                      <div ref={invChatEndRef} />
                    </div>
                    <div style={{ display: "flex", gap: 8 }}>
                      <input type="text" value={invChatInput} onChange={e => setInvChatInput(e.target.value)} onKeyDown={e => e.key === "Enter" && askInvoice()} placeholder="Ask about this invoice..." style={{ flex: 1 }} />
                      <button className="btn-primary" onClick={askInvoice} disabled={!invChatInput.trim()}>→</button>
                    </div>
                  </div>
                </div>
              </div>
            )}
          </div>
        )}

        {/* ════════ ANALYTICS TAB ════════ */}
        {activeTab === "analytics" && (
          <div style={{ display: "grid", gridTemplateColumns: "1fr 360px", gap: 20, height: "calc(100vh - 160px)" }}>

            {/* Stats */}
            <div style={{ overflowY: "auto", display: "flex", flexDirection: "column", gap: 16 }}>
              {invoices.length === 0 ? (
                <div style={{ textAlign: "center", padding: "4rem", color: "#475569" }}>
                  <div style={{ fontSize: 48, marginBottom: 12 }}>📊</div>
                  <div style={{ marginBottom: 16 }}>Process invoices first to see analytics</div>
                  <button className="btn-primary" onClick={() => setActiveTab("upload")}>Go to Upload</button>
                </div>
              ) : (
                <>
                  {/* Summary cards */}
                  <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: 12 }}>
                    {[
                      { label: "Total Portfolio", value: fmt(totalVal), color: "#10b981" },
                      { label: "Total Tax", value: fmt(totalTax), color: "#6366f1" },
                      { label: "Avg Invoice", value: fmt(Math.round(totalVal / (invoices.length || 1))), color: "#f59e0b" },
                      { label: "Flagged", value: `${flaggedN} / ${invoices.length}`, color: "#ef4444" },
                    ].map(s => (
                      <div key={s.label} className="stat-card">
                        <div style={{ fontSize: 11, color: "#475569", marginBottom: 4 }}>{s.label}</div>
                        <div className="mono" style={{ fontSize: 20, fontWeight: 700, color: s.color }}>{s.value}</div>
                      </div>
                    ))}
                  </div>

                  {/* Vendor breakdown */}
                  <div className="card" style={{ padding: "16px 20px" }}>
                    <div style={{ fontSize: 12, fontWeight: 600, color: "#475569", letterSpacing: "0.08em", marginBottom: 12 }}>VENDOR BREAKDOWN</div>
                    <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 13 }}>
                      <thead>
                        <tr>
                          {["Vendor", "Invoices", "Total Value", "Tax", "Status"].map(h => (
                            <th key={h} style={{ textAlign: "left", padding: "8px 12px", color: "#475569", fontSize: 11, fontWeight: 600, borderBottom: "1px solid #1e2030" }}>{h}</th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {Object.entries(
                          invoices.reduce((acc, inv) => {
                            const v = inv.extracted?.vendor_name || "Unknown";
                            if (!acc[v]) acc[v] = { count: 0, total: 0, tax: 0, flagged: 0 };
                            acc[v].count++;
                            acc[v].total += inv.extracted?.total_amount || 0;
                            acc[v].tax   += inv.extracted?.tax_amount || 0;
                            if (inv.status === "flagged") acc[v].flagged++;
                            return acc;
                          }, {})
                        ).sort(([,a],[,b]) => b.total - a.total).map(([vendor, d]) => (
                          <tr key={vendor} style={{ borderBottom: "1px solid #1a1a27" }}>
                            <td style={{ padding: "9px 12px", fontWeight: 500 }}>{vendor}</td>
                            <td style={{ padding: "9px 12px", color: "#64748b" }}>{d.count}</td>
                            <td className="mono" style={{ padding: "9px 12px", color: "#10b981" }}>{fmt(d.total)}</td>
                            <td className="mono" style={{ padding: "9px 12px", color: "#6366f1" }}>{fmt(d.tax)}</td>
                            <td style={{ padding: "9px 12px" }}>
                              {d.flagged > 0
                                ? <span style={{ background: "#ef444420", color: "#ef4444", fontSize: 11, padding: "2px 8px", borderRadius: 20 }}>{d.flagged} flagged</span>
                                : <span style={{ background: "#10b98120", color: "#10b981", fontSize: 11, padding: "2px 8px", borderRadius: 20 }}>Clean</span>
                              }
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>

                  {/* Category breakdown */}
                  <div className="card" style={{ padding: "16px 20px" }}>
                    <div style={{ fontSize: 12, fontWeight: 600, color: "#475569", letterSpacing: "0.08em", marginBottom: 12 }}>CATEGORY BREAKDOWN</div>
                    <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
                      {Object.entries(
                        invoices.reduce((acc, inv) => {
                          const c = inv.extracted?.category || "other";
                          acc[c] = (acc[c] || 0) + (inv.extracted?.total_amount || 0);
                          return acc;
                        }, {})
                      ).sort(([,a],[,b]) => b - a).map(([cat, val]) => {
                        const pct = totalVal > 0 ? (val / totalVal) * 100 : 0;
                        return (
                          <div key={cat}>
                            <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 4, fontSize: 13 }}>
                              <span style={{ textTransform: "capitalize" }}>{cat}</span>
                              <span className="mono" style={{ color: "#10b981" }}>{fmt(val)}</span>
                            </div>
                            <div style={{ background: "#1e2030", borderRadius: 4, height: 6 }}>
                              <div style={{ background: "#6366f1", height: 6, borderRadius: 4, width: `${pct}%` }} />
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                </>
              )}
            </div>

            {/* Global AI Chat */}
            <div className="card" style={{ padding: "16px", display: "flex", flexDirection: "column", height: "100%" }}>
              <div style={{ fontSize: 12, fontWeight: 600, color: "#475569", letterSpacing: "0.08em", marginBottom: 12 }}>
                🧠 AI ANALYTICS CHAT
                <span style={{ fontSize: 10, color: "#334155", fontWeight: 400, marginLeft: 6 }}>Knows all {invoices.length} invoices</span>
              </div>

              {/* Suggestions */}
              {globalChat.length === 0 && (
                <div style={{ marginBottom: 12, display: "flex", flexDirection: "column", gap: 5 }}>
                  {SUGGESTIONS.map(s => (
                    <button key={s} onClick={() => setGlobalQ(s)} style={{ textAlign: "left", background: "#0f0f13", border: "1px solid #1e2030", borderRadius: 8, padding: "7px 10px", fontSize: 12, color: "#94a3b8", transition: "all 0.1s" }}>
                      {s}
                    </button>
                  ))}
                </div>
              )}

              <div style={{ flex: 1, overflowY: "auto", display: "flex", flexDirection: "column", gap: 10, marginBottom: 12 }}>
                {globalChat.map((m, i) => (
                  <div key={i} style={{ display: "flex", justifyContent: m.role === "user" ? "flex-end" : "flex-start" }}>
                    <div className={m.role === "user" ? "msg-user" : "msg-ai"}>{m.content}</div>
                  </div>
                ))}
                {globalLoading && (
                  <div className="msg-ai" style={{ alignSelf: "flex-start", color: "#475569" }}>
                    Analyzing {invoices.length} invoices...
                  </div>
                )}
                <div ref={chatEndRef} />
              </div>

              <div style={{ display: "flex", gap: 8 }}>
                <input
                  type="text"
                  value={globalQ}
                  onChange={e => setGlobalQ(e.target.value)}
                  onKeyDown={e => e.key === "Enter" && askGlobal()}
                  placeholder={invoices.length ? `Ask across all ${invoices.length} invoices...` : "Process invoices first"}
                  disabled={!invoices.length}
                  style={{ flex: 1 }}
                />
                <button className="btn-primary" onClick={askGlobal} disabled={!globalQ.trim() || !invoices.length || globalLoading}>→</button>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
