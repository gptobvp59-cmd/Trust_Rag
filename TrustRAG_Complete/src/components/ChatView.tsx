import React, { useEffect, useRef, useState } from "react";
import {
  Send,
  Copy,
  Download,
  Paperclip,
  Mic,
  MicOff,
  Globe,
  Brain,
  Sparkles,
  CheckCircle2,
  AlertTriangle,
  XCircle,
  ExternalLink,
  Plus,
  Volume2,
  VolumeX,
  Camera,
  CameraOff,
  ScanLine,
} from "lucide-react";
import { api } from "../lib/api";
import type { NavSection, TrustRAGRunResult } from "../lib/types";

interface ChatMessageItem {
  id: string;
  role: "user" | "assistant";
  content: string;
  model?: string;
  provider?: string;
  answerId?: string;
  runData?: TrustRAGRunResult;
  generationMode?: string;
  groundingLinks?: Array<{ title: string; uri: string }>;
  multimodalNote?: string;
  createdAt: string;
}

interface ChatViewProps {
  onInspectRun: (answerId: string, target: NavSection) => void;
}

interface BrowserSpeechRecognitionResult {
  isFinal: boolean;
  [index: number]: { transcript: string };
  length: number;
}

interface BrowserSpeechRecognitionEvent extends Event {
  resultIndex: number;
  results: ArrayLike<BrowserSpeechRecognitionResult>;
}

interface BrowserSpeechRecognitionInstance {
  continuous: boolean;
  interimResults: boolean;
  lang: string;
  onresult: ((event: BrowserSpeechRecognitionEvent) => void) | null;
  onerror: ((event: Event & { error?: string }) => void) | null;
  onend: (() => void) | null;
  start(): void;
  stop(): void;
}

type BrowserSpeechRecognitionConstructor = new () => BrowserSpeechRecognitionInstance;

const cleanChatText = (text: string): string => {
  let value = (text || "").replace(/\r\n/g, "\n").replace(/\r/g, "\n");
  value = value
    .replace(/â€”/g, "—")
    .replace(/â€“/g, "–")
    .replace(/â€™/g, "’")
    .replace(/â€œ/g, "“")
    .replace(/â€\u009d/g, "”")
    .replace(/â€˜/g, "‘")
    .replace(/Â/g, "");
  value = value.replace(/^#{1,6}\s*/gm, "");
  value = value.replace(/\*\*([^*]+)\*\*/g, "$1");
  value = value.replace(/__([^_]+)__/g, "$1");
  value = value.replace(/(^|[^*])\*([^*\n]+)\*(?!\*)/g, "$1$2");
  value = value.replace(/^\s*[-*]\s+/gm, "");
  value = value.replace(/^---+\s*$/gm, "");
  value = value.replace(/^___+\s*$/gm, "");
  value = value.replace(/^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)+\|?\s*$/gm, "");
  value = value.replace(/\|\s*/g, "  ");
  value = value.replace(/\$\$?/g, "");
  return value.replace(/\n{3,}/g, "\n\n").trim();
};

export const ChatView: React.FC<ChatViewProps> = ({ onInspectRun }) => {
  const [conversations, setConversations] = useState<Array<{ id: string; title: string }>>([]);
  const [activeConvId, setActiveConvId] = useState<string>("");
  const [messages, setMessages] = useState<ChatMessageItem[]>([]);
  const [input, setInput] = useState("");
  const [mode, setMode] = useState<"trustrag" | "direct_chat">("direct_chat");
  const [selectedModel, setSelectedModel] = useState("gemini-3.5-flash-lite");
  const [useHighThinking, setUseHighThinking] = useState(false);
  const [useSearchGrounding, setUseSearchGrounding] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [copiedId, setCopiedId] = useState<string | null>(null);

  // Multimodal attachment state
  const [attachedFile, setAttachedFile] = useState<File | null>(null);
  const [preferVisionPro, setPreferVisionPro] = useState(false);

  // Deep Research drawer state
  const [researchOpen, setResearchOpen] = useState(false);
  const [researchTopic, setResearchTopic] = useState("");
  const [researchStatus, setResearchStatus] = useState<string | null>(null);
  const [researchThoughts, setResearchThoughts] = useState<string[]>([]);
  const [researchOutput, setResearchOutput] = useState<string>("");

  // Live microphone transcription state
  const [isRecording, setIsRecording] = useState(false);
  const [interimText, setInterimText] = useState("");
  const [voiceResponses, setVoiceResponses] = useState(false);
  const [handsFree, setHandsFree] = useState(false);
  const [wakeMode, setWakeMode] = useState(false);
  const [wakeActive, setWakeActive] = useState(false);
  const [voiceTurn, setVoiceTurn] = useState<"idle" | "listening" | "thinking" | "speaking">("idle");
  const [selectedVoice, setSelectedVoice] = useState("");
  const [cameraOpen, setCameraOpen] = useState(false);
  const [motionLevel, setMotionLevel] = useState(0);
  const recognitionRef = useRef<BrowserSpeechRecognitionInstance | null>(null);
  const handsFreeRef = useRef(false);
  const voiceResponsesRef = useRef(false);
  const wakeModeRef = useRef(false);
  const wakeActiveRef = useRef(true);
  const voiceSubmitRef = useRef(false);
  const lastSubmittedVoiceRef = useRef("");
  const lastVoiceSubmitAtRef = useRef(0);
  const recognitionRestartTimerRef = useRef<number | null>(null);
  const recognitionStartingRef = useRef(false);
  const cameraStreamRef = useRef<MediaStream | null>(null);
  const cameraVideoRef = useRef<HTMLVideoElement | null>(null);
  const cameraCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const motionFrameRef = useRef<number | null>(null);

  const threadEndRef = useRef<HTMLDivElement | null>(null);

  const loadConversations = async () => {
    try {
      const res = await api.listConversations();
      setConversations(res.conversations);
    } catch {
      // non-fatal
    }
  };

  useEffect(() => {
    loadConversations();
  }, []);

  useEffect(() => {
    threadEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  useEffect(() => {
    handsFreeRef.current = handsFree;
  }, [handsFree]);

  useEffect(() => {
    voiceResponsesRef.current = voiceResponses;
  }, [voiceResponses]);

  useEffect(() => {
    wakeModeRef.current = wakeMode;
  }, [wakeMode]);

  useEffect(() => {
    return () => {
      recognitionRef.current?.stop();
      if (recognitionRestartTimerRef.current !== null) {
        window.clearTimeout(recognitionRestartTimerRef.current);
      }
      window.speechSynthesis?.cancel();
      cameraStreamRef.current?.getTracks().forEach((track) => track.stop());
      if (motionFrameRef.current !== null) cancelAnimationFrame(motionFrameRef.current);
    };
  }, []);

  const openConversation = async (id: string) => {
    setActiveConvId(id);
    setError(null);
    try {
      const res = await api.getConversation(id);
      const mapped: ChatMessageItem[] = res.messages.map((m) => {
        let meta: Record<string, unknown> = {};
        try {
          meta = m.metadata_json ? JSON.parse(m.metadata_json) : {};
        } catch {
          meta = {};
        }
        return {
          id: m.id,
          role: m.role === "user" ? "user" : "assistant",
          content: cleanChatText(m.content),
          model: m.model,
          provider: m.provider,
          answerId: m.answer_id,
          groundingLinks: (meta.groundingLinks as Array<{ title: string; uri: string }>) || [],
          createdAt: m.created_at,
        };
      });
      setMessages(mapped);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to load conversation");
    }
  };

  const handleNewChat = () => {
    setActiveConvId("");
    setMessages([]);
    setError(null);
  };

  const speakText = (text: string) => {
    if (!voiceResponsesRef.current || !("speechSynthesis" in window)) return;
    window.speechSynthesis.cancel();
    const utterance = new SpeechSynthesisUtterance(cleanChatText(text));
    const voices = window.speechSynthesis.getVoices();
    if (selectedVoice) {
      utterance.voice = voices.find((voice) => voice.name === selectedVoice) || null;
    }
    utterance.rate = 1;
    utterance.pitch = 1;
    utterance.volume = 1;
    setVoiceTurn("speaking");
    if (handsFreeRef.current && recognitionRef.current) {
      if (recognitionRestartTimerRef.current !== null) {
        window.clearTimeout(recognitionRestartTimerRef.current);
        recognitionRestartTimerRef.current = null;
      }
      recognitionRef.current.stop();
      setIsRecording(false);
    }
    utterance.onend = () => {
      setVoiceTurn(handsFreeRef.current ? "listening" : "idle");
      if (handsFreeRef.current && recognitionRef.current) {
        try {
          recognitionRef.current.start();
          setIsRecording(true);
        } catch {
          // Recognition may already be active.
        }
      }
    };
    window.speechSynthesis.speak(utterance);
  };

  const sendTextMessage = async (text: string) => {
    const userText = text.trim();
    if (!userText || voiceSubmitRef.current) return;
    const now = Date.now();
    if (lastSubmittedVoiceRef.current === userText && now - lastVoiceSubmitAtRef.current < 2500) return;
    lastSubmittedVoiceRef.current = userText;
    lastVoiceSubmitAtRef.current = now;
    voiceSubmitRef.current = true;
    if (handsFreeRef.current && recognitionRef.current) {
      if (recognitionRestartTimerRef.current !== null) {
        window.clearTimeout(recognitionRestartTimerRef.current);
        recognitionRestartTimerRef.current = null;
      }
      recognitionRef.current.stop();
      setIsRecording(false);
    }
    setError(null);
    setLoading(true);
    setVoiceTurn("thinking");
    setMessages((prev) => [
      ...prev,
      {
        id: crypto.randomUUID(),
        role: "user",
        content: userText,
        createdAt: new Date().toISOString(),
      },
    ]);
    setInput("");

    try {
      const res = await api.sendChat({
        message: userText,
        conversationId: activeConvId || undefined,
        mode,
        model: selectedModel,
        useHighThinking,
        useSearchGrounding,
      });
      setActiveConvId(res.conversationId);
      const answer = cleanChatText(res.finalAnswer);
      setMessages((prev) => [
        ...prev,
        {
          id: crypto.randomUUID(),
          role: "assistant",
          content: answer,
          model: res.model,
          provider: res.provider,
          answerId: res.answerId,
          generationMode: res.generationMode,
          runData: res.mode === "trustrag" ? res : undefined,
          groundingLinks: res.groundingLinks,
          createdAt: new Date().toISOString(),
        },
      ]);
      speakText(answer);
      await loadConversations();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to generate response.");
    } finally {
      voiceSubmitRef.current = false;
      setLoading(false);
      if (handsFreeRef.current && !voiceResponsesRef.current) setVoiceTurn("listening");
    }
  };

  const executeSystemCommand = async (spoken: string) => {
    try {
      const result = await api.executeVoiceCommand(spoken);
      setMessages((prev) => [
        ...prev,
        {
          id: crypto.randomUUID(),
          role: "assistant",
          content: result.message,
          provider: "local-system",
          createdAt: new Date().toISOString(),
        },
      ]);
      if (voiceResponsesRef.current) speakText(result.message);
      setVoiceTurn(handsFreeRef.current ? "listening" : "idle");
      return result.ok;
    } catch (err) {
      const text = err instanceof Error ? err.message : "System command failed.";
      setError(text);
      setVoiceTurn(handsFreeRef.current ? "listening" : "idle");
      return false;
    }
  };

  const stopCamera = () => {
    if (motionFrameRef.current !== null) {
      cancelAnimationFrame(motionFrameRef.current);
      motionFrameRef.current = null;
    }
    cameraStreamRef.current?.getTracks().forEach((track) => track.stop());
    cameraStreamRef.current = null;
    setCameraOpen(false);
    setMotionLevel(0);
  };

  const takeSnapshot = () => {
    const video = cameraVideoRef.current;
    if (!video || video.readyState < 2) return;
    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext("2d")?.drawImage(video, 0, 0, canvas.width, canvas.height);
    const link = document.createElement("a");
    link.download = `trustview-${Date.now()}.png`;
    link.href = canvas.toDataURL("image/png");
    link.click();
  };

  const toggleCamera = async () => {
    if (cameraOpen) {
      stopCamera();
      return;
    }
    try {
      setError(null);
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: false,
      });
      cameraStreamRef.current = stream;
      setCameraOpen(true);
      await new Promise((resolve) => setTimeout(resolve, 50));
      if (cameraVideoRef.current) {
        cameraVideoRef.current.srcObject = stream;
        await cameraVideoRef.current.play();
      }

      const canvas = cameraCanvasRef.current;
      const video = cameraVideoRef.current;
      if (!canvas || !video) return;
      const context = canvas.getContext("2d", { willReadFrequently: true });
      let previous: Uint8ClampedArray | null = null;

      const scan = () => {
        if (!cameraStreamRef.current || video.readyState < 2) {
          motionFrameRef.current = requestAnimationFrame(scan);
          return;
        }
        canvas.width = 160;
        canvas.height = 90;
        context?.drawImage(video, 0, 0, canvas.width, canvas.height);
        if (context) {
          const frame = context.getImageData(0, 0, canvas.width, canvas.height).data;
          if (previous) {
            let changed = 0;
            for (let i = 0; i < frame.length; i += 16) {
              if (Math.abs(frame[i] - previous[i]) > 25 ||
                  Math.abs(frame[i + 1] - previous[i + 1]) > 25 ||
                  Math.abs(frame[i + 2] - previous[i + 2]) > 25) changed += 1;
            }
            setMotionLevel(Math.min(100, Math.round((changed / (frame.length / 16)) * 100)));
          }
          previous = new Uint8ClampedArray(frame);
        }
        motionFrameRef.current = requestAnimationFrame(scan);
      };
      motionFrameRef.current = requestAnimationFrame(scan);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Camera access failed.");
    }
  };

  const handleSend = async (e: React.FormEvent) => {
    e.preventDefault();
    if ((!input.trim() && !attachedFile) || loading) return;
    setError(null);
    setLoading(true);

    const userText =
      input.trim() ||
      `Analyze attached file "${attachedFile?.name}" and summarize its key factual claims.`;
    const userMsgId = crypto.randomUUID();
    setMessages((prev) => [
      ...prev,
      {
        id: userMsgId,
        role: "user",
        content: attachedFile ? `${userText}\n[Attached: ${attachedFile.name}]` : userText,
        createdAt: new Date().toISOString(),
      },
    ]);
    setInput("");

    try {
      if (attachedFile) {
        const fileToAnalyze = attachedFile;
        setAttachedFile(null);
        const mm = await api.analyzeMultimodal(fileToAnalyze, userText, preferVisionPro);
        setMessages((prev) => [
          ...prev,
          {
            id: crypto.randomUUID(),
            role: "assistant",
            content: mm.analysis,
            model: mm.model,
            provider: "gemini-multimodal",
            multimodalNote: `${mm.filename} (${mm.mimeType})`,
            createdAt: new Date().toISOString(),
          },
        ]);
        speakText(mm.analysis);
      } else {
        const res = await api.sendChat({
          message: userText,
          conversationId: activeConvId || undefined,
          mode,
          model: selectedModel,
          useHighThinking,
          useSearchGrounding,
        });
        setActiveConvId(res.conversationId);
        setMessages((prev) => [
          ...prev,
          {
            id: crypto.randomUUID(),
            role: "assistant",
            content: cleanChatText(res.finalAnswer),
            model: res.model,
            provider: res.provider,
            answerId: res.answerId,
            generationMode: res.generationMode,
            runData: res.mode === "trustrag" ? res : undefined,
            groundingLinks: res.groundingLinks,
            createdAt: new Date().toISOString(),
          },
        ]);
        speakText(res.finalAnswer);
        await loadConversations();
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to generate response.");
    } finally {
      setLoading(false);
    }
  };

  const handleCopy = (id: string, text: string) => {
    navigator.clipboard.writeText(text);
    setCopiedId(id);
    setTimeout(() => setCopiedId(null), 1500);
  };

  const handleExportConversation = () => {
    const payload = {
      conversationId: activeConvId || "unsaved",
      exportedAt: new Date().toISOString(),
      messages,
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `trustrag_conversation_${Date.now()}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const toggleLiveTranscription = async () => {
    if (isRecording) {
      recognitionRef.current?.stop();
      recognitionRef.current = null;
      handsFreeRef.current = false;
      setHandsFree(false);
      setIsRecording(false);
      setInterimText("");
      return;
    }

    try {
      setError(null);
      const speechWindow = window as typeof window & {
        SpeechRecognition?: BrowserSpeechRecognitionConstructor;
        webkitSpeechRecognition?: BrowserSpeechRecognitionConstructor;
      };
      const Recognition = speechWindow.SpeechRecognition || speechWindow.webkitSpeechRecognition;
      if (!Recognition) {
        throw new Error("Voice recognition is not supported by this browser. Use Chrome or Edge.");
      }

      const recognition = new Recognition();
      recognition.continuous = true;
      recognition.interimResults = true;
      recognition.lang = "en-US";
      recognitionRef.current = recognition;

      recognition.onresult = (event) => {
        let interim = "";
        let finalText = "";
        for (let i = event.resultIndex; i < event.results.length; i += 1) {
          const transcript = event.results[i][0]?.transcript || "";
          if (event.results[i].isFinal) finalText += transcript;
          else interim += transcript;
        }
        setInterimText(interim);
        if (!finalText.trim()) return;
        const spoken = finalText.trim();
        setInterimText("");
        setInput(spoken);

        const commandWithoutWake = spoken
          .replace(/hey jarvis/gi, "")
          .replace(/\bjarvis\b/gi, "")
          .replace(/hey trust rag/gi, "")
          .replace(/^\s*,?\s*/, "")
          .trim();
        const command = (commandWithoutWake || spoken).toLowerCase();
        if (wakeModeRef.current) {
          const wakeMatch = command.includes("hey jarvis") ||
            command.includes("jarvis") ||
            command.includes("hey trust rag");
          if (!wakeActiveRef.current) {
            if (wakeMatch) {
              wakeActiveRef.current = true;
              setWakeActive(true);
              if (commandWithoutWake) {
                setInput(commandWithoutWake);
                const systemCommand = /^(open|launch)\s+(notepad|calculator|settings|task manager|file explorer|browser|control panel|powershell|command prompt|microsoft edge|google chrome|visual studio code|vscode|paint|snipping tool|camera|on screen keyboard|device manager|sound settings|network settings|bluetooth settings|date and time)\b/i.test(commandWithoutWake);
                if (systemCommand) {
                  void executeSystemCommand(commandWithoutWake);
                } else {
                  void sendTextMessage(commandWithoutWake);
                }
                return;
              }
              else {
                if (voiceResponsesRef.current) {
                  speakText("I'm listening.");
                } else {
                  setVoiceTurn("listening");
                }
              }
            }
            return;
          }
        }

        if (/\b(go to sleep|stop listening|turn off hands free)\b/.test(command)) {
          handsFreeRef.current = false;
          wakeActiveRef.current = false;
          setHandsFree(false);
          setWakeActive(false);
          recognitionRef.current?.stop();
          recognitionRef.current = null;
          setIsRecording(false);
          setVoiceTurn("idle");
          if (voiceResponsesRef.current) speakText("Hands-free mode is off.");
          return;
        }

        if (/^(erase|format|delete|flash firmware|kill process|disable security|change account password)\b/.test(command)) {
          void api.planJarvisCommand(commandWithoutWake || spoken).then((plan) => {
            if (!plan.requiresConfirmation) {
              setMessages((prev) => [...prev, {
                id: crypto.randomUUID(),
                role: "assistant",
                content: plan.message,
                provider: "jarvis-safety",
                createdAt: new Date().toISOString(),
              }]);
              return;
            }
            const approved = window.confirm(`${plan.message}\n\nConfirm this restricted action?`);
            if (plan.confirmationToken) {
              void api.confirmJarvisCommand(plan.confirmationToken, approved).then((result) => {
                setMessages((prev) => [...prev, {
                  id: crypto.randomUUID(),
                  role: "assistant",
                  content: result.message,
                  provider: "jarvis-safety",
                  createdAt: new Date().toISOString(),
                }]);
                if (voiceResponsesRef.current) speakText(result.message);
              });
            }
          });
          return;
        }

        const safeSystemCommand = /^(open|launch)\s+(notepad|calculator|settings|task manager|file explorer|browser|control panel|powershell|command prompt|microsoft edge|google chrome|visual studio code|vscode|paint|snipping tool|camera|on screen keyboard|device manager|directx diagnostic|system information|windows update|optional updates|account settings|email accounts|sign-in options|windows security|backup settings|startup apps|installed apps|default apps|recovery|sound settings|network settings|bluetooth settings|date and time)\b/.test(command);
        if (safeSystemCommand) {
          void executeSystemCommand(commandWithoutWake || spoken);
          return;
        }

        if (command.includes("open camera") || command.includes("start camera")) {
          void toggleCamera();
        } else if (command.includes("close camera") || command.includes("stop camera")) {
          stopCamera();
        } else if (command.includes("take snapshot") || command.includes("take photo")) {
          takeSnapshot();
        } else if (command.includes("turn off voice response") || command.includes("stop speaking")) {
          window.speechSynthesis.cancel();
          voiceResponsesRef.current = false;
          setVoiceResponses(false);
        } else if (command.includes("turn on voice response") || command.includes("speak responses")) {
          voiceResponsesRef.current = true;
          setVoiceResponses(true);
        } else if (handsFreeRef.current) {
          void sendTextMessage(spoken);
        }
      };

      recognition.onerror = (event) => {
        if (event.error === "aborted" || event.error === "no-speech") {
          recognitionStartingRef.current = false;
          return;
        }
        if (event.error === "not-allowed") {
          setError("Microphone permission was denied.");
          recognitionRef.current = null;
          setIsRecording(false);
          handsFreeRef.current = false;
          setHandsFree(false);
          return;
        }
        setError(`Voice recognition stopped: ${event.error || "unknown"}. Tap the microphone to reconnect.`);
        recognitionRef.current = null;
        setIsRecording(false);
      };
      recognition.onend = () => {
        if (recognitionRef.current === recognition) {
          if (recognitionRestartTimerRef.current !== null) {
            window.clearTimeout(recognitionRestartTimerRef.current);
          }
          recognitionRestartTimerRef.current = window.setTimeout(() => {
            recognitionRestartTimerRef.current = null;
            if (recognitionRef.current === recognition && !recognitionStartingRef.current) {
              recognitionStartingRef.current = true;
              try {
                recognition.start();
              } catch {
                recognitionStartingRef.current = false;
              }
              window.setTimeout(() => {
                recognitionStartingRef.current = false;
              }, 500);
            }
          }, 500);
        }
      };

      recognition.start();
      recognitionStartingRef.current = false;

      setIsRecording(true);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Microphone access failed.");
      setIsRecording(false);
    }
  };

  const handleStartDeepResearch = async () => {
    if (!researchTopic.trim()) return;
    setResearchStatus("starting");
    setResearchThoughts([]);
    setResearchOutput("");
    setError(null);
    try {
      const start = await api.startDeepResearch(researchTopic.trim());
      setResearchStatus(start.status || "in_progress");
      const poll = async () => {
        const res = await api.pollDeepResearch(start.interactionId);
        setResearchStatus(res.status);
        setResearchThoughts(res.thoughts || []);
        if (res.output) setResearchOutput(res.output);
        if (res.status === "in_progress" || res.status === "pending") {
          setTimeout(poll, 4000);
        }
      };
      setTimeout(poll, 3000);
    } catch (err) {
      setResearchStatus("failed");
      setError(err instanceof Error ? err.message : "Deep Research failed.");
    }
  };

  return (
    <div className="grid grid-cols-1 lg:grid-cols-4 gap-6 h-[calc(100vh-8.5rem)] min-h-[600px]">
      {/* Left Conversation History */}
      <div className="lg:col-span-1 rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 flex flex-col overflow-hidden">
        <div className="p-4 border-b border-slate-200 dark:border-slate-800 flex items-center justify-between">
          <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
            Research Threads
          </h2>
          <button
            onClick={handleNewChat}
            className="inline-flex items-center gap-1 px-2.5 py-1 text-xs font-medium rounded-md bg-blue-600 text-white hover:bg-blue-700 cursor-pointer"
          >
            <Plus className="w-3.5 h-3.5" />
            New
          </button>
        </div>
        <div className="flex-1 overflow-y-auto divide-y divide-slate-100 dark:divide-slate-800/70">
          {conversations.length === 0 ? (
            <div className="p-4 text-xs text-slate-500">No saved conversations yet.</div>
          ) : (
            conversations.map((c) => (
              <button
                key={c.id}
                onClick={() => openConversation(c.id)}
                className={`w-full text-left px-4 py-3 text-xs transition-colors cursor-pointer ${
                  activeConvId === c.id
                    ? "bg-blue-50 dark:bg-blue-950/30 text-blue-700 dark:text-blue-300 font-medium"
                    : "text-slate-700 dark:text-slate-300 hover:bg-slate-50 dark:hover:bg-slate-800/40"
                }`}
              >
                <div className="truncate">{c.title}</div>
              </button>
            ))
          )}
        </div>
        <div className="p-3 border-t border-slate-200 dark:border-slate-800 space-y-2">
          <button
            onClick={() => setResearchOpen((v) => !v)}
            className="w-full inline-flex items-center justify-center gap-2 px-3 py-2 text-xs font-medium rounded-md border border-slate-300 dark:border-slate-700 hover:bg-slate-50 dark:hover:bg-slate-800 cursor-pointer"
          >
            <Sparkles className="w-3.5 h-3.5 text-blue-600" />
            {researchOpen ? "Hide Deep Research" : "Deep Research Agent"}
          </button>
          <button
            onClick={handleExportConversation}
            disabled={messages.length === 0}
            className="w-full inline-flex items-center justify-center gap-2 px-3 py-2 text-xs font-medium rounded-md border border-slate-200 dark:border-slate-800 text-slate-600 dark:text-slate-400 hover:bg-slate-50 dark:hover:bg-slate-800 disabled:opacity-40 cursor-pointer"
          >
            <Download className="w-3.5 h-3.5" />
            Export Thread JSON
          </button>
        </div>
      </div>

      {/* Main Chat Pane */}
      <div className="lg:col-span-3 rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 flex flex-col overflow-hidden">
        {/* Toolbar */}
        <div className="px-4 py-3 border-b border-slate-200 dark:border-slate-800 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-1 p-1 rounded-lg bg-slate-100 dark:bg-slate-800">
            <button
              onClick={() => setMode("trustrag")}
              className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                mode === "trustrag"
                  ? "bg-white dark:bg-slate-900 text-slate-900 dark:text-slate-100 shadow-sm"
                  : "text-slate-600 dark:text-slate-400"
              }`}
            >
              TrustRAG Verified Pipeline
            </button>
            <button
              onClick={() => setMode("direct_chat")}
              className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                mode === "direct_chat"
                  ? "bg-white dark:bg-slate-900 text-slate-900 dark:text-slate-100 shadow-sm"
                  : "text-slate-600 dark:text-slate-400"
              }`}
            >
              Multi-Turn Chat
            </button>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <select
              value={selectedModel}
              onChange={(e) => setSelectedModel(e.target.value)}
              className="px-2.5 py-1.5 text-xs font-mono rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
            >
              <option value="gemini-3.5-flash-lite">gemini-3.5-flash-lite</option>
            </select>

            <button
              type="button"
              onClick={() => setUseHighThinking((v) => !v)}
              className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium rounded-md border transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                useHighThinking
                  ? "border-blue-600 bg-blue-50 dark:bg-blue-950/40 text-blue-700 dark:text-blue-300"
                  : "border-slate-300 dark:border-slate-700 text-slate-600 dark:text-slate-400"
              }`}
            >
              <Brain className="w-3.5 h-3.5" />
              High Thinking
            </button>

            <button
              type="button"
              onClick={() => setUseSearchGrounding((v) => !v)}
              className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium rounded-md border transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                useSearchGrounding
                  ? "border-blue-600 bg-blue-50 dark:bg-blue-950/40 text-blue-700 dark:text-blue-300"
                  : "border-slate-300 dark:border-slate-700 text-slate-600 dark:text-slate-400"
              }`}
            >
              <Globe className="w-3.5 h-3.5" />
              Google Search
            </button>
          </div>
        </div>

        {/* Optional Deep Research Drawer */}
        {researchOpen && (
          <div className="p-4 border-b border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="text-xs font-semibold text-slate-900 dark:text-slate-100">
                Autonomous Deep Research (deep-research-preview-04-2026)
              </div>
              {researchStatus && (
                <span className="text-xs font-mono text-blue-600 dark:text-blue-400">
                  Status: {researchStatus}
                </span>
              )}
            </div>
            <div className="flex gap-2">
              <input
                type="text"
                value={researchTopic}
                onChange={(e) => setResearchTopic(e.target.value)}
                placeholder="Enter a research topic for autonomous multi-step web synthesis..."
                className="flex-1 px-3 py-1.5 text-xs rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900"
              />
              <button
                onClick={handleStartDeepResearch}
                className="px-3 py-1.5 text-xs font-medium rounded-md bg-blue-600 text-white hover:bg-blue-700 cursor-pointer whitespace-nowrap"
              >
                Start Research
              </button>
            </div>
            {researchThoughts.length > 0 && (
              <div className="text-xs text-slate-600 dark:text-slate-400 space-y-1 max-h-24 overflow-y-auto">
                {researchThoughts.map((t, i) => (
                  <div key={i}>• {t}</div>
                ))}
              </div>
            )}
            {researchOutput && (
              <div className="p-3 rounded border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 text-xs max-h-48 overflow-y-auto whitespace-pre-wrap">
                {researchOutput}
              </div>
            )}
          </div>
        )}

        {/* Messages Scroll Thread */}
        <div className="flex-1 overflow-y-auto p-5 space-y-6">
          {messages.length === 0 && (
            <div className="h-full flex flex-col items-center justify-center text-center max-w-lg mx-auto space-y-3">
              <h3 className="text-base font-semibold text-slate-900 dark:text-slate-100">
                Evidence-Verified Research Assistant
              </h3>
              <p className="text-xs text-slate-500 dark:text-slate-400 leading-relaxed">
                Ask questions grounded in your uploaded Knowledge Base. TrustRAG retrieves hybrid semantic + BM25 evidence, extracts atomic claims, runs NLI verification, and performs adaptive correction or calibrated abstention. You can also attach PDF, DOCX, XLSX, PPTX, image, video, or audio files.
              </p>
            </div>
          )}

          {messages.map((msg) => (
            <div
              key={msg.id}
              className={`flex flex-col ${msg.role === "user" ? "items-end" : "items-start"}`}
            >
              <div
                className={`max-w-3xl rounded-lg p-4 text-sm leading-relaxed ${
                  msg.role === "user"
                    ? "bg-blue-600 text-white"
                    : "border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950 text-slate-900 dark:text-slate-100 w-full"
                }`}
              >
                <div className="whitespace-pre-wrap">{cleanChatText(msg.content)}</div>

                {msg.role === "assistant" && (
                  <div className="mt-4 pt-3 border-t border-slate-200 dark:border-slate-800 space-y-3 text-xs">
                    <div className="flex flex-wrap items-center justify-between gap-2 text-slate-500 dark:text-slate-400">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="font-mono">{msg.model || "trustrag"}</span>
                        {msg.multimodalNote && (
                          <>
                            <span aria-hidden="true">·</span>
                            <span>{msg.multimodalNote}</span>
                          </>
                        )}
                        {msg.runData && (
                          <>
                            <span aria-hidden="true">·</span>
                            <span className="inline-flex items-center gap-1 font-medium text-slate-800 dark:text-slate-200">
                              {msg.runData.status === "ABSTAINED" ? (
                                <AlertTriangle className="w-3.5 h-3.5 text-amber-600" />
                              ) : msg.runData.verificationReport.contradictedCount > 0 ? (
                                <XCircle className="w-3.5 h-3.5 text-red-600" />
                              ) : (
                                <CheckCircle2 className="w-3.5 h-3.5 text-emerald-600" />
                              )}
                              {msg.runData.status}
                            </span>
                            <span aria-hidden="true">·</span>
                            <span className="font-mono tabular-nums">
                              Confidence {(msg.runData.confidence * 100).toFixed(0)}%
                            </span>
                            <span aria-hidden="true">·</span>
                            <span className="font-mono tabular-nums">
                              Claims {msg.runData.verificationReport.supportedCount}/
                              {msg.runData.verificationReport.totalClaims} supported
                            </span>
                            <span aria-hidden="true">·</span>
                            <span className="font-mono tabular-nums">
                              {msg.runData.latencyMs}ms
                            </span>
                            {(msg.runData.generationMode || msg.generationMode) && (
                              <>
                                <span aria-hidden="true">·</span>
                                <span
                                  className={`font-mono text-[11px] ${
                                    (msg.runData.generationMode || msg.generationMode) === "EXTRACTIVE_FALLBACK"
                                      ? "text-amber-600 dark:text-amber-400 font-semibold"
                                      : "text-slate-500"
                                  }`}
                                >
                                  Gen: {msg.runData.generationMode || msg.generationMode}
                                </span>
                              </>
                            )}
                            {msg.runData.verificationReport.verificationMode && (
                              <>
                                <span aria-hidden="true">·</span>
                                <span className="font-mono text-[11px] text-slate-500">
                                  NLI: {msg.runData.verificationReport.verificationMode}
                                </span>
                              </>
                            )}
                          </>
                        )}
                      </div>
                      <button
                        onClick={() => handleCopy(msg.id, msg.content)}
                        className="inline-flex items-center gap-1 hover:text-slate-900 dark:hover:text-slate-100 cursor-pointer"
                      >
                        <Copy className="w-3.5 h-3.5" />
                        {copiedId === msg.id ? "Copied" : "Copy"}
                      </button>
                    </div>

                    {msg.runData && msg.runData.citations.length > 0 && (
                      <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-slate-600 dark:text-slate-400">
                        <span className="font-medium text-slate-700 dark:text-slate-300">
                          Citations:
                        </span>
                        {msg.runData.citations.map((c, idx) => (
                          <span key={c.chunkId} className="font-mono">
                            [{idx + 1}] {c.filename} (p.{c.pageNumber})
                          </span>
                        ))}
                      </div>
                    )}

                    {msg.groundingLinks && msg.groundingLinks.length > 0 && (
                      <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
                        <span className="font-medium text-slate-700 dark:text-slate-300">
                          Web Sources:
                        </span>
                        {msg.groundingLinks.map((g) => (
                          <a
                            key={g.uri}
                            href={g.uri}
                            target="_blank"
                            rel="noreferrer"
                            className="inline-flex items-center gap-1 text-blue-600 dark:text-blue-400 hover:underline"
                          >
                            {g.title}
                            <ExternalLink className="w-3 h-3" />
                          </a>
                        ))}
                      </div>
                    )}

                    {(msg.runData || msg.answerId) && (
                      <div className="flex flex-wrap items-center gap-3 pt-1">
                        <button
                          onClick={() =>
                            onInspectRun((msg.runData?.answerId || msg.answerId)!, "verification")
                          }
                          className="text-blue-600 dark:text-blue-400 hover:underline cursor-pointer"
                        >
                          Inspect Claim Verification
                        </button>
                        <span aria-hidden="true">·</span>
                        <button
                          onClick={() =>
                            onInspectRun((msg.runData?.answerId || msg.answerId)!, "correction")
                          }
                          className="text-blue-600 dark:text-blue-400 hover:underline cursor-pointer"
                        >
                          {msg.runData
                            ? `View Correction Timeline (${msg.runData.iterationsCount} steps)`
                            : "View Correction Timeline"}
                        </button>
                      </div>
                    )}
                  </div>
                )}
              </div>
            </div>
          ))}

          {loading && (
            <div className="p-4 rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950 text-xs text-slate-500 font-mono">
              Running hybrid retrieval, generation, NLI claim verification, and adaptive correction...
            </div>
          )}
          <div ref={threadEndRef} />
        </div>

        {/* Error banner */}
        {error && (
          <div className="mx-4 mb-2 px-3 py-2 rounded border border-red-200 dark:border-red-900 bg-red-50 dark:bg-red-950/30 text-xs text-red-700 dark:text-red-300">
            {error}
          </div>
        )}

        {/* Composer */}
        <form
          onSubmit={handleSend}
          className="p-4 border-t border-slate-200 dark:border-slate-800 space-y-2"
        >
          {cameraOpen && (
            <div className="relative overflow-hidden rounded-lg border border-slate-200 dark:border-slate-800 bg-black">
              <video
                ref={cameraVideoRef}
                muted
                playsInline
                className="w-full max-h-72 object-contain"
              />
              <canvas ref={cameraCanvasRef} className="hidden" />
              <div className="absolute left-3 top-3 flex items-center gap-2 rounded-md bg-black/70 px-2 py-1 text-[11px] text-white">
                <ScanLine className="h-3.5 w-3.5" />
                Motion {motionLevel}%
              </div>
              <button
                type="button"
                onClick={takeSnapshot}
                className="absolute bottom-3 right-3 rounded-md bg-white px-3 py-1.5 text-xs font-semibold text-slate-900"
              >
                Snapshot
              </button>
            </div>
          )}

          {attachedFile && (
            <div className="flex items-center justify-between px-3 py-1.5 rounded bg-slate-100 dark:bg-slate-800 text-xs">
              <span className="truncate font-mono">
                Attached: {attachedFile.name} ({Math.round(attachedFile.size / 1024)} KB)
              </span>
              <div className="flex items-center gap-3">
                {(attachedFile.type.startsWith("image/") ||
                  attachedFile.type.startsWith("video/")) && (
                  <label className="inline-flex items-center gap-1.5 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={preferVisionPro}
                      onChange={(e) => setPreferVisionPro(e.target.checked)}
                    />
                    <span>Use gemini-4-neon</span>
                  </label>
                )}
                <button
                  type="button"
                  onClick={() => setAttachedFile(null)}
                  className="text-red-600 hover:underline cursor-pointer"
                >
                  Remove
                </button>
              </div>
            </div>
          )}

          {interimText && (
            <div className="text-xs font-mono text-blue-600 dark:text-blue-400">
              Live transcript: {interimText}
            </div>
          )}

          {handsFree && (
            <div className="flex flex-wrap items-center gap-2 rounded-md border border-blue-200 dark:border-blue-900 bg-blue-50/70 dark:bg-blue-950/20 px-3 py-2 text-xs">
              <span className={`h-2 w-2 rounded-full ${
                voiceTurn === "speaking" ? "bg-purple-500" :
                voiceTurn === "thinking" ? "bg-amber-500 animate-pulse" :
                voiceTurn === "listening" ? "bg-emerald-500 animate-pulse" : "bg-slate-400"
              }`} />
              <span className="font-semibold text-slate-700 dark:text-slate-200">
                {wakeMode && !wakeActive ? "Say: Hey Jarvis" :
                  voiceTurn === "thinking" ? "Jarvis is thinking" :
                  voiceTurn === "speaking" ? "Jarvis is speaking" :
                  "Listening for your next command"}
              </span>
              <button
                type="button"
                onClick={() => {
                  const next = !wakeModeRef.current;
                  wakeModeRef.current = next;
                  setWakeMode(next);
                  wakeActiveRef.current = !next;
                  setWakeActive(!next);
                }}
                className="ml-auto rounded border border-slate-300 dark:border-slate-700 px-2 py-1"
              >
                Wake word: {wakeMode ? "On" : "Off"}
              </button>
              <select
                value={selectedVoice}
                onChange={(event) => setSelectedVoice(event.target.value)}
                className="max-w-48 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 px-2 py-1"
                aria-label="Voice persona"
              >
                <option value="">Automatic voice</option>
                {typeof window !== "undefined" && window.speechSynthesis
                  ? window.speechSynthesis.getVoices().map((voice) => (
                      <option key={voice.name} value={voice.name}>{voice.name}</option>
                    ))
                  : null}
              </select>
              <details className="w-full rounded border border-slate-200 dark:border-slate-800 px-2 py-1 text-[11px]">
                <summary className="cursor-pointer font-medium">Available system commands</summary>
                <div className="mt-1 leading-relaxed text-slate-600 dark:text-slate-400">
                  Open Notepad, Calculator, Settings, Task Manager, File Explorer, Browser, Control Panel,
                  PowerShell, Command Prompt, Microsoft Edge, Google Chrome, Visual Studio Code, Paint,
                  Snipping Tool, Camera, On-Screen Keyboard, Device Manager, Sound Settings, Network Settings,
                  Bluetooth Settings, Date and Time, Windows Update, Account Settings, Windows Security,
                  Installed Apps, Startup Apps, Recovery, or System Information.
                  <div className="mt-2 flex flex-wrap gap-2">
                    <button
                      type="button"
                      onClick={() => void executeSystemCommand("open notepad")}
                      className="rounded border border-slate-300 dark:border-slate-700 px-2 py-1"
                    >
                      Test Open Notepad
                    </button>
                    <button
                      type="button"
                      onClick={() => void executeSystemCommand("open calculator")}
                      className="rounded border border-slate-300 dark:border-slate-700 px-2 py-1"
                    >
                      Test Open Calculator
                    </button>
                  </div>
                </div>
              </details>
            </div>
          )}

          <div className="flex items-center gap-2">
            <label
              title="Attach PDF, DOCX, XLSX, PPTX, Image, Video, or Audio"
              className="p-2.5 rounded-lg border border-slate-300 dark:border-slate-700 hover:bg-slate-50 dark:hover:bg-slate-800 cursor-pointer shrink-0"
            >
              <Paperclip className="w-4 h-4 text-slate-600 dark:text-slate-300" />
              <input
                type="file"
                accept=".pdf,.docx,.xlsx,.pptx,.txt,.md,image/*,video/*,audio/*"
                className="hidden"
                onChange={(e) => setAttachedFile(e.target.files?.[0] || null)}
              />
            </label>

            <button
              type="button"
              onClick={toggleLiveTranscription}
              title={isRecording ? "Stop live transcription" : "Start live mic transcription"}
              className={`p-2.5 rounded-lg border shrink-0 cursor-pointer transition-colors ${
                isRecording
                  ? "border-red-500 bg-red-50 dark:bg-red-950/40 text-red-600"
                  : "border-slate-300 dark:border-slate-700 hover:bg-slate-50 dark:hover:bg-slate-800 text-slate-600 dark:text-slate-300"
              }`}
            >
              {isRecording ? <MicOff className="w-4 h-4" /> : <Mic className="w-4 h-4" />}
            </button>

            <button
              type="button"
              onClick={() => {
                const next = !voiceResponsesRef.current;
                voiceResponsesRef.current = next;
                setVoiceResponses(next);
                if (!next) window.speechSynthesis.cancel();
              }}
              title={voiceResponses ? "Turn off spoken responses" : "Turn on spoken responses"}
              className={`p-2.5 rounded-lg border shrink-0 cursor-pointer ${
                voiceResponses
                  ? "border-blue-500 bg-blue-50 dark:bg-blue-950/40 text-blue-600"
                  : "border-slate-300 dark:border-slate-700 text-slate-600 dark:text-slate-300"
              }`}
            >
              {voiceResponses ? <Volume2 className="w-4 h-4" /> : <VolumeX className="w-4 h-4" />}
            </button>

            <button
              type="button"
              onClick={toggleCamera}
              title={cameraOpen ? "Close camera" : "Open camera"}
              className={`p-2.5 rounded-lg border shrink-0 cursor-pointer ${
                cameraOpen
                  ? "border-emerald-500 bg-emerald-50 dark:bg-emerald-950/40 text-emerald-600"
                  : "border-slate-300 dark:border-slate-700 text-slate-600 dark:text-slate-300"
              }`}
            >
              {cameraOpen ? <CameraOff className="w-4 h-4" /> : <Camera className="w-4 h-4" />}
            </button>

            <button
              type="button"
              onClick={() => {
                const next = !handsFreeRef.current;
                handsFreeRef.current = next;
                setHandsFree(next);
                wakeActiveRef.current = !wakeModeRef.current;
                setWakeActive(!wakeModeRef.current);
                voiceResponsesRef.current = next ? true : voiceResponsesRef.current;
                if (next) setVoiceResponses(true);
                if (next && !isRecording) void toggleLiveTranscription();
                if (!next && isRecording) {
                  recognitionRef.current?.stop();
                  recognitionRef.current = null;
                  setIsRecording(false);
                  setInterimText("");
                  window.speechSynthesis.cancel();
                }
              }}
              title="Hands-free mode sends final voice transcripts automatically"
              className={`hidden sm:inline-flex px-2.5 py-2 text-[11px] rounded-lg border shrink-0 cursor-pointer ${
                handsFree
                  ? "border-blue-600 bg-blue-600 text-white"
                  : "border-slate-300 dark:border-slate-700 text-slate-600 dark:text-slate-300"
              }`}
            >
              Hands-free
            </button>

            <input
              type="text"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              placeholder={
                attachedFile
                  ? "Ask a question about the attached file..."
                  : "Ask a research question grounded in your Knowledge Base..."
              }
              className="flex-1 px-3.5 py-2 text-sm rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 focus:outline-none focus:ring-2 focus:ring-blue-600/30"
            />

            <button
              type="submit"
              disabled={loading || (!input.trim() && !attachedFile)}
              className="inline-flex items-center gap-2 px-4 py-2 text-sm font-medium rounded-lg bg-blue-600 text-white hover:bg-blue-700 disabled:opacity-40 cursor-pointer shrink-0"
            >
              <Send className="w-4 h-4" />
              Send
            </button>
          </div>
        </form>
      </div>
    </div>
  );
};
