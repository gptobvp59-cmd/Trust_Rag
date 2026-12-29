import { useEffect, useState } from "react";
import {
  LayoutDashboard,
  MessageSquare,
  Database,
  Search,
  ShieldCheck,
  GitBranch,
  BarChart3,
  FlaskConical,
  Settings,
  BookOpen,
  Sun,
  Moon,
  Menu,
  X,
} from "lucide-react";
import type { NavSection } from "./lib/types";
import { OverviewView } from "./components/OverviewView";
import { ChatView } from "./components/ChatView";
import { KnowledgeBaseView } from "./components/KnowledgeBaseView";
import { RetrievalView } from "./components/RetrievalView";
import { VerificationView } from "./components/VerificationView";
import { CorrectionView } from "./components/CorrectionView";
import { EvaluationView } from "./components/EvaluationView";
import { ExperimentsView } from "./components/ExperimentsView";
import { SettingsView } from "./components/SettingsView";
import { DocumentationView } from "./components/DocumentationView";

const NAV_ITEMS: Array<{ id: NavSection; label: string; icon: typeof LayoutDashboard }> = [
  { id: "overview", label: "Overview", icon: LayoutDashboard },
  { id: "chat", label: "AI Chat", icon: MessageSquare },
  { id: "documents", label: "Knowledge Base", icon: Database },
  { id: "retrieval", label: "Retrieval Analysis", icon: Search },
  { id: "verification", label: "Evidence Verification", icon: ShieldCheck },
  { id: "correction", label: "Adaptive Correction", icon: GitBranch },
  { id: "evaluation", label: "Evaluation Center", icon: BarChart3 },
  { id: "experiments", label: "Experiments", icon: FlaskConical },
  { id: "settings", label: "Model Settings", icon: Settings },
  { id: "documentation", label: "Documentation", icon: BookOpen },
];

export default function App() {
  const [section, setSection] = useState<NavSection>("overview");
  const [dark, setDark] = useState<boolean>(false);
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [selectedAnswerId, setSelectedAnswerId] = useState<string | null>(null);

  useEffect(() => {
    const root = document.documentElement;
    if (dark) {
      root.classList.add("dark");
    } else {
      root.classList.remove("dark");
    }
  }, [dark]);

  const handleInspectRun = (answerId: string, target: NavSection) => {
    setSelectedAnswerId(answerId);
    setSection(target);
  };

  const activeItem = NAV_ITEMS.find((n) => n.id === section)!;

  return (
    <div className="min-h-screen flex bg-slate-50 dark:bg-slate-950 text-slate-900 dark:text-slate-100">
      {/* Sidebar */}
      <aside
        className={`fixed inset-y-0 left-0 z-40 w-64 border-r border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 flex flex-col transition-transform lg:static lg:translate-x-0 ${
          mobileMenuOpen ? "translate-x-0" : "-translate-x-full"
        }`}
      >
        <div className="h-14 px-5 border-b border-slate-200 dark:border-slate-800 flex items-center justify-between">
          <button
            onClick={() => setSection("overview")}
            className="text-base font-bold tracking-tight text-slate-900 dark:text-slate-100 whitespace-nowrap shrink-0 cursor-pointer"
          >
            TrustRAG
          </button>
          <button
            onClick={() => setMobileMenuOpen(false)}
            className="lg:hidden p-1.5 text-slate-500 cursor-pointer"
            aria-label="Close navigation"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <nav className="flex-1 p-3 space-y-1 overflow-y-auto">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = section === item.id;
            return (
              <button
                key={item.id}
                onClick={() => {
                  setSection(item.id);
                  setMobileMenuOpen(false);
                }}
                className={`w-full flex items-center gap-3 px-3 py-2 text-xs font-medium rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  active
                    ? "bg-blue-50 dark:bg-blue-950/40 text-blue-700 dark:text-blue-300"
                    : "text-slate-600 dark:text-slate-400 hover:bg-slate-100 dark:hover:bg-slate-800/60 hover:text-slate-900 dark:hover:text-slate-100"
                }`}
              >
                <Icon className="w-4 h-4 shrink-0" />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        <div className="p-4 border-t border-slate-200 dark:border-slate-800 text-xs text-slate-500 dark:text-slate-400">
          Adaptive Self-Correcting RAG
        </div>
      </aside>

      {/* Main Content Area */}
      <div className="flex-1 flex flex-col min-w-0">
        {/* Top Bar (Clean 3-Zone Contract) */}
        <header className="h-14 px-6 border-b border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 flex items-center justify-between gap-8">
          <div className="flex items-center gap-3 min-w-0">
            <button
              onClick={() => setMobileMenuOpen(true)}
              className="lg:hidden p-1.5 rounded-md border border-slate-200 dark:border-slate-800 cursor-pointer"
              aria-label="Open navigation"
            >
              <Menu className="w-4 h-4" />
            </button>
            <div className="text-xs text-slate-500 dark:text-slate-400 truncate">
              <span>TrustRAG</span>
              <span className="mx-2">/</span>
              <span className="font-medium text-slate-900 dark:text-slate-100">
                {activeItem.label}
              </span>
            </div>
          </div>

          <div className="flex items-center gap-3 shrink-0">
            <button
              onClick={() => setDark((d) => !d)}
              aria-label="Toggle color theme"
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-lg border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 text-slate-700 dark:text-slate-300 hover:bg-slate-50 dark:hover:bg-slate-800 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              {dark ? <Sun className="w-3.5 h-3.5" /> : <Moon className="w-3.5 h-3.5" />}
              <span>{dark ? "Light Mode" : "Dark Mode"}</span>
            </button>
          </div>
        </header>

        <main className="flex-1 p-6 lg:p-8 max-w-[1360px] w-full mx-auto">
          {section === "overview" && <OverviewView onNavigate={setSection} />}
          {section === "chat" && <ChatView onInspectRun={handleInspectRun} />}
          {section === "documents" && <KnowledgeBaseView />}
          {section === "retrieval" && <RetrievalView />}
          {section === "verification" && <VerificationView selectedAnswerId={selectedAnswerId} />}
          {section === "correction" && <CorrectionView selectedAnswerId={selectedAnswerId} />}
          {section === "evaluation" && <EvaluationView />}
          {section === "experiments" && <ExperimentsView />}
          {section === "settings" && <SettingsView />}
          {section === "documentation" && <DocumentationView />}
        </main>
      </div>
    </div>
  );
}
