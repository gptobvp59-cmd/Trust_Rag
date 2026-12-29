declare const process: { env: Record<string, string | undefined> };

interface ApiResponse {
  status: (code: number) => ApiResponse;
  json: (data: unknown) => void;
}

export default function handler(_req: unknown, res: ApiResponse) {
  res.status(200).json({
    status: "ok",
    app: "TrustRAG",
    backend: "vercel-serverless",
    groqConfigured: Boolean((process.env.GROQ_API_KEY || "").trim()),
    groqModel: (process.env.GROQ_MODEL || "qwen/qwen3.8-27b").trim(),
    fastapiConfigured: Boolean((process.env.FASTAPI_URL || "").trim()),
  });
}
