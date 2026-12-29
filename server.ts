import "dotenv/config";
import { spawn, spawnSync, type ChildProcess } from "node:child_process";
import http from "node:http";
import { existsSync } from "node:fs";
import https from "node:https";
import path from "node:path";
import express, { type Request, type Response } from "express";
import { WebSocket, WebSocketServer } from "ws";
import { createServer as createViteServer } from "vite";

function resolveUpstreamUrl(): string {
  const controlPlanePort = (process.env.CONTROL_PLANE_PORT || "").trim();
  const safePort =
    process.env.FASTAPI_PORT && process.env.FASTAPI_PORT !== controlPlanePort
      ? process.env.FASTAPI_PORT
      : controlPlanePort === "8001"
      ? "8002"
      : "8001";

  const rawEnvUrl = (process.env.FASTAPI_URL || "").trim();
  if (rawEnvUrl) {
    try {
      const parsed = new URL(rawEnvUrl);
      const isLoopback =
        parsed.hostname === "127.0.0.1" ||
        parsed.hostname === "localhost" ||
        parsed.hostname === "::1";
      const port = parsed.port || (parsed.protocol === "https:" ? "443" : "80");
      if (controlPlanePort && isLoopback && port === controlPlanePort) {
        console.warn(
          `[TrustRAG] Ignoring FASTAPI_URL (${rawEnvUrl}) because port ${controlPlanePort} is reserved by CONTROL_PLANE_PORT; using http://127.0.0.1:${safePort} instead.`
        );
        return `http://127.0.0.1:${safePort}`;
      }
      return rawEnvUrl.replace(/\/+$/, "");
    } catch {
      console.warn(`[TrustRAG] Invalid FASTAPI_URL '${rawEnvUrl}'; falling back to http://127.0.0.1:${safePort}.`);
    }
  }
  return `http://127.0.0.1:${safePort}`;
}

const FASTAPI_URL = resolveUpstreamUrl();
const parsedUpstream = new URL(FASTAPI_URL);

function isLoopbackHost(hostname: string): boolean {
  return hostname === "127.0.0.1" || hostname === "localhost" || hostname === "::1";
}

function checkPythonHealthy(urlStr: string): Promise<boolean> {
  return new Promise((resolve) => {
    const target = new URL("/api/health", urlStr);
    const transport = target.protocol === "https:" ? https : http;
    const req = transport.get(
      target,
      { timeout: 1500 },
      (res) => {
        let body = "";
        res.on("data", (chunk) => {
          body += chunk;
        });
        res.on("end", () => {
          if (res.statusCode !== 200) {
            resolve(false);
            return;
          }
          try {
            const parsed = JSON.parse(body);
            resolve(parsed?.backend === "fastapi" || parsed?.app === "TrustRAG");
          } catch {
            resolve(false);
          }
        });
      }
    );
    req.on("error", () => resolve(false));
    req.on("timeout", () => {
      req.destroy();
      resolve(false);
    });
  });
}

function resolvePythonExecutable(): string | null {
  // Prefer the project's isolated environment and its pinned backend dependencies.
  const venvPython = process.platform === "win32"
    ? path.resolve(process.cwd(), ".venv", "Scripts", "python.exe")
    : path.resolve(process.cwd(), ".venv", "bin", "python");
  if (existsSync(venvPython)) {
    const check = spawnSync(venvPython, ["--version"], { stdio: "ignore" });
    if (check.status === 0) return venvPython;
  }
  if (process.platform === "win32") {
    const bundledCandidates = [
      String.raw`C:\Program Files\pgAdmin 4\python\python.exe`,
      path.resolve(process.env.LOCALAPPDATA || "", "Programs", "PostgreSQL", "17.12-portable", "pgsql", "pgAdmin 4", "python", "python.exe"),
    ];
    for (const candidate of bundledCandidates) {
      if (existsSync(candidate)) {
        const check = spawnSync(candidate, ["--version"], { stdio: "ignore" });
        if (check.status === 0) return candidate;
      }
    }
  }
  for (const cmd of process.platform === "win32" ? ["python", "python3"] : ["python3", "python"]) {
    const check = spawnSync(cmd, ["--version"], { stdio: "ignore" });
    if (check.status === 0) return cmd;
  }
  return null;
}

function hasFullFastAPIStack(pythonBin: string): boolean {
  const probe = spawnSync(
    pythonBin,
    ["-c", "import fastapi, uvicorn, sqlalchemy, pydantic"],
    { stdio: "ignore" }
  );
  return probe.status === 0;
}

async function ensurePythonBackendRunning(): Promise<ChildProcess | null> {
  if (process.env.DISABLE_AUTO_PYTHON_BACKEND === "true") {
    return null;
  }
  if (!isLoopbackHost(parsedUpstream.hostname)) {
    return null;
  }
  if (await checkPythonHealthy(FASTAPI_URL)) {
    return null;
  }

  const pythonBin = resolvePythonExecutable();
  if (!pythonBin) {
    console.warn("[TrustRAG] Python runtime not found on PATH; external backend must be started manually.");
    return null;
  }

  const targetPort = parsedUpstream.port || "8001";
  const targetHost = parsedUpstream.hostname === "localhost" ? "127.0.0.1" : parsedUpstream.hostname;
  const useUvicorn = hasFullFastAPIStack(pythonBin);
  const bundledWindowsPython = process.platform === "win32" && /pgAdmin 4/i.test(pythonBin);
  const args = bundledWindowsPython
    ? [
        "-c",
        `import sys, runpy; sys.path.insert(0, ${JSON.stringify(process.cwd())}); runpy.run_module('backend.app.standalone_server', run_name='__main__')`,
        "--host",
        targetHost,
        "--port",
        targetPort,
      ]
    : useUvicorn
    ? ["-m", "uvicorn", "backend.app.main:app", "--host", targetHost, "--port", targetPort]
    : ["-m", "backend.app.standalone_server", "--host", targetHost, "--port", targetPort];

  console.log(
    `[TrustRAG] Starting authoritative Python backend (${useUvicorn ? "FastAPI/Uvicorn" : "Python stdlib runtime"}) on ${FASTAPI_URL}...`
  );
  const child = spawn(pythonBin, args, {
    cwd: process.cwd(),
    env: { ...process.env, FASTAPI_PORT: targetPort, PYTHONPATH: process.cwd() },
    stdio: "inherit",
  });

  for (let i = 0; i < 30; i += 1) {
    if (child.exitCode !== null) {
      break;
    }
    if (await checkPythonHealthy(FASTAPI_URL)) {
      console.log(`[TrustRAG] Python backend ready at ${FASTAPI_URL}`);
      return child;
    }
    await new Promise((r) => setTimeout(r, 200));
  }

  return child;
}

function proxyApiToFastAPI(req: Request, res: Response) {
  const isHttps = parsedUpstream.protocol === "https:";
  const transport = isHttps ? https : http;
  const targetPort = parsedUpstream.port
    ? Number(parsedUpstream.port)
    : isHttps
    ? 443
    : 80;

  const headers: http.OutgoingHttpHeaders = {
    ...req.headers,
    host: parsedUpstream.host,
  };
  delete headers.connection;

  const proxyReq = transport.request(
    {
      protocol: parsedUpstream.protocol,
      hostname: parsedUpstream.hostname,
      port: targetPort,
      method: req.method,
      path: req.originalUrl,
      headers,
      timeout: 120_000,
    },
    (proxyRes) => {
      res.status(proxyRes.statusCode || 502);
      for (const [key, val] of Object.entries(proxyRes.headers)) {
        if (val !== undefined && key.toLowerCase() !== "transfer-encoding") {
          res.setHeader(key, val);
        }
      }
      proxyRes.pipe(res, { end: true });
    }
  );

  proxyReq.on("timeout", () => {
    proxyReq.destroy(new Error("FastAPI upstream request timed out."));
  });

  proxyReq.on("error", (err) => {
    if (!res.headersSent) {
      res.status(503).json({
        error: `TrustRAG Python backend unreachable at ${FASTAPI_URL}: ${err.message}`,
        hint: `Start the authoritative Python backend with: python -m uvicorn backend.app.main:app --host 127.0.0.1 --port ${targetPort}`,
      });
    } else {
      res.end();
    }
  });

  req.pipe(proxyReq, { end: true });
}

async function startServer() {
  let pythonChild = await ensurePythonBackendRunning();
  const backendWatchdog = setInterval(() => {
    void (async () => {
      if (await checkPythonHealthy(FASTAPI_URL)) return;
      if (pythonChild && pythonChild.exitCode === null) return;
      pythonChild = await ensurePythonBackendRunning();
    })();
  }, 10_000);
  const stopChild = () => {
    clearInterval(backendWatchdog);
    if (pythonChild && pythonChild.exitCode === null) {
      pythonChild.kill("SIGTERM");
    }
  };
  process.on("SIGINT", () => {
    stopChild();
    process.exit(0);
  });
  process.on("SIGTERM", () => {
    stopChild();
    process.exit(0);
  });
  process.on("exit", stopChild);

  const app = express();

  // Reverse proxy all API calls to the authoritative Python backend.
  app.use("/api", proxyApiToFastAPI);

  const server = http.createServer(app);

  // Thin WebSocket proxy to FastAPI (/ws/transcribe)
  const wss = new WebSocketServer({ server, path: "/ws/transcribe" });
  wss.on("connection", (clientWs) => {
    const wsProtocol = parsedUpstream.protocol === "https:" ? "wss:" : "ws:";
    const upstreamWsUrl = `${wsProtocol}//${parsedUpstream.host}/ws/transcribe`;
    const upstreamWs = new WebSocket(upstreamWsUrl);
    const pendingMessages: string[] = [];

    upstreamWs.on("open", () => {
      for (const msg of pendingMessages) {
        upstreamWs.send(msg);
      }
      pendingMessages.length = 0;
    });

    upstreamWs.on("message", (data) => {
      if (clientWs.readyState === WebSocket.OPEN) {
        clientWs.send(data.toString());
      }
    });

    upstreamWs.on("error", (err) => {
      if (clientWs.readyState === WebSocket.OPEN) {
        clientWs.send(
          JSON.stringify({
            error: `FastAPI WebSocket proxy error (${upstreamWsUrl}): ${err.message}`,
          })
        );
        clientWs.close();
      }
    });

    upstreamWs.on("close", () => {
      if (clientWs.readyState === WebSocket.OPEN) {
        clientWs.close();
      }
    });

    clientWs.on("message", (raw) => {
      const text = raw.toString();
      if (upstreamWs.readyState === WebSocket.OPEN) {
        upstreamWs.send(text);
      } else {
        pendingMessages.push(text);
      }
    });

    clientWs.on("close", () => {
      if (upstreamWs.readyState === WebSocket.OPEN || upstreamWs.readyState === WebSocket.CONNECTING) {
        upstreamWs.close();
      }
    });
  });

  if (process.env.NODE_ENV === "production") {
    const distPath = path.resolve(process.cwd(), "dist");
    app.use(express.static(distPath));
    app.get("/{*path}", (_req, res) => {
      res.sendFile(path.join(distPath, "index.html"));
    });
  } else {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  }

  const PORT = 3000;
  server.listen(PORT, "0.0.0.0", () => {
    console.log(`TrustRAG Vite/Proxy host listening on http://0.0.0.0:${PORT} -> Python Backend ${FASTAPI_URL}`);
  });
}

startServer().catch((err) => {
  console.error("Failed to start TrustRAG Vite/Proxy server:", err);
  process.exit(1);
});
