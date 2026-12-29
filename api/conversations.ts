interface ApiRequest {
  method?: string;
}

interface ApiResponse {
  status: (code: number) => ApiResponse;
  json: (data: unknown) => void;
}

export default function handler(req: ApiRequest, res: ApiResponse) {
  if (req.method === "GET") {
    res.status(200).json({ conversations: [] });
    return;
  }
  res.status(405).json({ detail: "Method not allowed." });
}
