declare const process: { env: Record<string, string | undefined> };

interface ApiRequest {
  method?: string;
  body?: unknown;
  on?: (event: string, listener: (...args: unknown[]) => void) => void;
}

interface ApiResponse {
  status: (code: number) => ApiResponse;
  json: (data: unknown) => void;
  setHeader: (name: string, value: string) => void;
  end: (data?: string) => void;
}

async function readBody(req: ApiRequest): Promise<Record<string, unknown>> {
  if (req.body && typeof req.body === "object") {
    return req.body as Record<string, unknown>;
  }
  if (typeof req.body === "string") {
    try {
      return JSON.parse(req.body) as Record<string, unknown>;
    } catch {
      return {};
    }
  }
  if (!req.on) return {};
  return new Promise((resolve) => {
    const chunks: string[] = [];
    req.on!("data", (chunk: unknown) => {
      chunks.push(String(chunk));
    });
    req.on!("end", () => {
      try {
        resolve(JSON.parse(chunks.join("") || "{}") as Record<string, unknown>);
      } catch {
        resolve({});
      }
    });
    req.on!("error", () => resolve({}));
  });
}

export default async function handler(req: ApiRequest, res: ApiResponse) {
  res.setHeader("Access-Control-Allow-Origin", "*");
  res.setHeader("Access-Control-Allow-Methods", "POST, OPTIONS");
  res.setHeader("Access-Control-Allow-Headers", "Content-Type, Authorization");

  if (req.method === "OPTIONS") {
    res.status(204).end();
    return;
  }

  if (req.method !== "POST") {
    res.status(405).json({ detail: "Method not allowed. Use POST." });
    return;
  }

  const body = await readBody(req);
  const message = String(body.message || "").trim();
  const mode = String(body.mode || "direct_chat");
  const model = String(body.model || process.env.GROQ_MODEL || "qwen/qwen3.8-27b").trim();
  const conversationId =
    typeof body.conversationId === "string" && body.conversationId.trim()
      ? body.conversationId.trim()
      : crypto.randomUUID();

  if (!message) {
    res.status(400).json({ detail: "Message is required." });
    return;
  }

  const fastapiUrl = (process.env.FASTAPI_URL || "").trim().replace(/\/+$/, "");
  if (fastapiUrl) {
    try {
      const upstream = await fetch(`${fastapiUrl}/api/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const text = await upstream.text();
      res.setHeader("Content-Type", "application/json");
      res.status(upstream.status).end(text);
      return;
    } catch (err) {
      res.status(502).json({
        detail: `Configured FASTAPI_URL (${fastapiUrl}) is unreachable: ${err instanceof Error ? err.message : String(err)}`,
      });
      return;
    }
  }

  if (mode === "trustrag") {
    res.status(503).json({
      detail:
        "TrustRAG Verified Pipeline requires the Python FastAPI backend (FAISS, SQLite, NLI verifier). Deploy backend/ and set FASTAPI_URL (or VITE_API_BASE_URL) in Vercel, or switch to Multi-Turn Chat for direct Groq responses.",
    });
    return;
  }

  const apiKey = (process.env.GROQ_API_KEY || "").trim();
  if (!apiKey) {
    res.status(500).json({
      detail:
        "GROQ_API_KEY is not set in Vercel Environment Variables. Add GROQ_API_KEY in Vercel Project Settings -> Environment Variables and redeploy.",
    });
    return;
  }

  try {
    const groqRes = await fetch("https://api.groq.com/openai/v1/chat/completions", {
      method: "POST",
      headers: {
        Authorization: `Bearer ${apiKey}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        model,
        messages: [
          {
            role: "system",
            content:
              "You are a helpful AI research assistant. Respond clearly and concisely in plain text.",
          },
          { role: "user", content: message },
        ],
        temperature: 0.2,
      }),
    });

    const data = (await groqRes.json().catch(() => ({}))) as {
      choices?: Array<{ message?: { content?: string } }>;
      error?: { message?: string };
    };

    if (!groqRes.ok) {
      res.status(groqRes.status).json({
        detail: data?.error?.message || `Groq API error (${groqRes.status}).`,
      });
      return;
    }

    const answer = data?.choices?.[0]?.message?.content?.trim() || "";
    res.status(200).json({
      conversationId,
      mode: "direct_chat",
      finalAnswer: answer,
      provider: "groq",
      model,
      generationMode: "LLM",
      groundingLinks: [],
    });
  } catch (err) {
    res.status(502).json({
      detail: `Failed to reach Groq API: ${err instanceof Error ? err.message : String(err)}`,
    });
  }
}
