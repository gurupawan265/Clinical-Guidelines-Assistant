import { type FormEvent, type KeyboardEvent, useEffect, useMemo, useRef, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import {
  BookOpen,
  ExternalLink,
  LoaderCircle,
  PanelLeft,
  Plus,
  Send,
  X,
} from 'lucide-react';
import {
  type ChatMessage,
  LoadingMessage,
  MessageItem,
  type SelectedCitation,
} from '@/components/chat-message';
import { EmptyState } from '@/components/empty-state';
import { PageHeader } from '@/components/page-header';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Sidebar } from '@/components/workspace-sidebar';
import { getHealthStatus, sendChatMessage } from '@/lib/api';
import { useTheme } from '@/lib/theme';

const CONVERSATION_KEY = 'clinical-guidelines-conversation-id';
const MESSAGES_KEY = 'clinical-guidelines-messages';

const starterPrompts = [
  'What are common symptoms of asthma?',
  'What is hypertension?',
  'What are common symptoms of diabetes?',
  'How is dengue virus transmitted?',
];

function makeId(): string {
  return typeof crypto !== 'undefined' && 'randomUUID' in crypto
    ? crypto.randomUUID()
    : `${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

function readSession<T>(key: string, fallback: T): T {
  try {
    const stored = sessionStorage.getItem(key);
    return stored ? (JSON.parse(stored) as T) : fallback;
  } catch {
    return fallback;
  }
}

function isSafeHttpUrl(url: string): boolean {
  return /^https?:\/\//i.test(url.trim());
}

function CitationDetailPanel({
  citation,
  onClose,
}: {
  citation: SelectedCitation;
  onClose: () => void;
}) {
  const { index, source } = citation;
  const hasExternalUrl = Boolean(source.url && isSafeHttpUrl(source.url));

  return (
    <div className="flex h-full flex-col">
      <div className="flex items-center justify-between gap-2 border-b border-border p-4">
        <div className="flex items-center gap-2">
          <Badge variant="navy">Citation [{index}]</Badge>
          {source.publisher && <Badge variant="teal">{source.publisher}</Badge>}
        </div>
        <Button
          type="button"
          variant="ghost"
          size="icon"
          onClick={onClose}
          aria-label="Close citation panel"
          className="size-8"
          data-testid="button-close-citation"
        >
          <X size={16} />
        </Button>
      </div>

      <div className="flex-1 space-y-5 overflow-y-auto p-4 sm:p-5">
        <div className="space-y-1.5">
          <p className="text-[11px] font-semibold uppercase tracking-[0.14em] text-muted-foreground">
            Source title
          </p>
          <h2 className="font-display text-base font-semibold leading-snug text-navy">
            {source.title || 'Clinical Guideline Reference'}
          </h2>
        </div>

        {source.section_path && (
          <div className="space-y-1">
            <p className="text-[11px] font-semibold uppercase tracking-[0.14em] text-muted-foreground">
              Section path
            </p>
            <p className="rounded-[12px] border border-border bg-background px-3 py-2 text-xs leading-5 text-foreground">
              {source.section_path}
            </p>
          </div>
        )}

        <div className="space-y-1.5">
          <p className="text-[11px] font-semibold uppercase tracking-[0.14em] text-muted-foreground">
            Retrieved chunk excerpt
          </p>
          <blockquote className="rounded-[12px] border border-teal/30 bg-background/80 p-3.5 text-sm leading-6 text-foreground">
            {source.excerpt?.trim() || 'No text excerpt was returned for this source.'}
          </blockquote>
        </div>

        {hasExternalUrl && (
          <div className="pt-1">
            <Button asChild variant="default" className="w-full justify-center">
              <a
                href={source.url}
                target="_blank"
                rel="noreferrer"
                data-testid="link-citation-original"
              >
                Open original guideline
                <ExternalLink size={15} aria-hidden="true" />
              </a>
            </Button>
          </div>
        )}
      </div>
    </div>
  );
}

export default function Home() {
  const [conversationId, setConversationId] = useState(() => readSession(CONVERSATION_KEY, '') || makeId());
  const [messages, setMessages] = useState<ChatMessage[]>(() => readSession<ChatMessage[]>(MESSAGES_KEY, []));
  const { isDarkMode, toggleTheme } = useTheme();
  const [draft, setDraft] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [hasConnectionError, setHasConnectionError] = useState(false);
  const [isMobileSidebarOpen, setIsMobileSidebarOpen] = useState(false);
  const [selectedCitation, setSelectedCitation] = useState<SelectedCitation | null>(null);

  const conversationIdRef = useRef(conversationId);
  conversationIdRef.current = conversationId;
  const scrollAnchor = useRef<HTMLDivElement>(null);
  const composerRef = useRef<HTMLTextAreaElement>(null);

  const { data: health, isPending: isHealthPending } = useQuery({
    queryKey: ['backend-health'],
    queryFn: getHealthStatus,
    staleTime: 60_000,
    retry: false,
  });

  const hasMessages = messages.length > 0;
  const canSend = draft.trim().length > 0 && !isLoading;
  const sessionLabel = useMemo(() => conversationId.slice(0, 8).toUpperCase(), [conversationId]);

  useEffect(() => {
    try {
      sessionStorage.setItem(CONVERSATION_KEY, JSON.stringify(conversationId));
    } catch {
      // Session persistence is best effort.
    }
  }, [conversationId]);

  useEffect(() => {
    try {
      sessionStorage.setItem(MESSAGES_KEY, JSON.stringify(messages));
    } catch {
      // Session persistence is best effort.
    }
  }, [messages]);

  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    const initialPrompt = params.get('prompt')?.trim();
    if (!initialPrompt) return;
    setDraft(initialPrompt);
    window.history.replaceState(null, '', window.location.pathname);
    composerRef.current?.focus();
  }, []);

  useEffect(() => {
    scrollAnchor.current?.scrollIntoView({ behavior: 'smooth', block: 'end' });
  }, [messages, isLoading]);

  useEffect(() => {
    if (!selectedCitation) return;
    const onKeyDown = (event: globalThis.KeyboardEvent) => {
      if (event.key === 'Escape') {
        setSelectedCitation(null);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [selectedCitation]);

  const sendPrompt = async (
    questionText: string,
    options?: { skipAppendUser?: boolean; removeErrorId?: string },
  ) => {
    const question = questionText.trim();
    if (!question || isLoading) return;

    const requestConversationId = conversationIdRef.current;
    setHasConnectionError(false);

    if (options?.removeErrorId) {
      setMessages((current) => current.filter((item) => item.id !== options.removeErrorId));
    } else if (!options?.skipAppendUser) {
      setDraft('');
      setMessages((current) => [...current, { id: makeId(), role: 'user', content: question }]);
    }

    setIsLoading(true);

    try {
      const response = await sendChatMessage({
        message: question,
        conversation_id: requestConversationId,
      });
      if (conversationIdRef.current !== requestConversationId) return;
      setMessages((current) => [
        ...current,
        {
          id: makeId(),
          role: 'assistant',
          content: response.answer,
          route: response.route,
          sources: response.sources,
        },
      ]);
    } catch (error) {
      if (conversationIdRef.current !== requestConversationId) return;
      setHasConnectionError(true);
      const message =
        error instanceof Error ? error.message : 'The chat service is unavailable. Please try again.';
      setMessages((current) => [
        ...current,
        { id: makeId(), role: 'error', content: message, retryPrompt: question },
      ]);
    } finally {
      if (conversationIdRef.current === requestConversationId) {
        setIsLoading(false);
      }
    }
  };

  const submitQuestion = async (event?: FormEvent) => {
    event?.preventDefault();
    await sendPrompt(draft);
  };

  const handleRetry = (errorId: string, prompt: string) => {
    void sendPrompt(prompt, { skipAppendUser: true, removeErrorId: errorId });
  };

  const handleComposerKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault();
      void submitQuestion();
    }
  };

  const usePrompt = (prompt: string) => {
    setDraft(prompt);
    composerRef.current?.focus();
  };

  const resetConversation = () => {
    const nextConversationId = makeId();
    conversationIdRef.current = nextConversationId;
    setConversationId(nextConversationId);
    setMessages([]);
    setDraft('');
    setHasConnectionError(false);
    setIsLoading(false);
    setSelectedCitation(null);
    try {
      sessionStorage.setItem(CONVERSATION_KEY, JSON.stringify(nextConversationId));
      sessionStorage.setItem(MESSAGES_KEY, JSON.stringify([]));
    } catch {
      // Session persistence is best effort.
    }
  };

  return (
    <div
      className={`clinical-shell relative flex h-[100dvh] flex-col overflow-hidden bg-background text-foreground ${
        isDarkMode ? 'dark' : ''
      }`}
    >
      <PageHeader
        sessionLabel={sessionLabel}
        isDarkMode={isDarkMode}
        onToggleTheme={toggleTheme}
      />

      {/* Mobile workspace bar (sidebar drawer trigger + quick new chat) */}
      <div className="flex shrink-0 items-center justify-between gap-2 border-b border-border/80 bg-surface/85 px-3 py-2 lg:hidden">
        <Button
          type="button"
          variant="outline"
          size="sm"
          onClick={() => setIsMobileSidebarOpen(true)}
          data-testid="button-open-drawer"
        >
          <PanelLeft size={15} aria-hidden="true" />
          Topics &amp; menu
        </Button>

        {hasMessages && (
          <Button
            type="button"
            variant="ghost"
            size="sm"
            onClick={resetConversation}
            data-testid="button-mobile-new-conversation"
          >
            <Plus size={14} aria-hidden="true" />
            New chat
          </Button>
        )}
      </div>

      {/* Main 3-part workspace: Left Sidebar | Message Area + Fixed Composer | Citation Panel */}
      <div className="relative z-10 mx-auto flex min-h-0 w-full max-w-[1440px] flex-1 overflow-hidden">
        <Sidebar
          onNewConversation={resetConversation}
          onSelectTopic={usePrompt}
          supportedTopics={health?.supported_topics}
          retrievalMode={health?.retrieval_mode}
          isTopicsLoading={isHealthPending}
          isMobileOpen={isMobileSidebarOpen}
          onCloseMobile={() => setIsMobileSidebarOpen(false)}
        />

        <div className="flex min-w-0 flex-1 flex-col">
          <div className="flex-1 overflow-y-auto px-3 sm:px-6 lg:px-10">
            <div className="mx-auto w-full max-w-3xl">
              {hasMessages ? (
                <div className="space-y-4 py-6 sm:space-y-5 sm:py-8" data-testid="message-list">
                  {messages.map((message) => (
                    <MessageItem
                      key={message.id}
                      message={message}
                      selectedCitation={selectedCitation}
                      onSelectCitation={setSelectedCitation}
                      onRetry={handleRetry}
                    />
                  ))}
                  {isLoading && <LoadingMessage />}
                  <div ref={scrollAnchor} />
                </div>
              ) : (
                <EmptyState starterPrompts={starterPrompts} onPrompt={usePrompt} />
              )}
            </div>
          </div>

          <footer className="shrink-0 border-t border-border/80 bg-surface/90 backdrop-blur-md">
            <div className="mx-auto w-full max-w-3xl px-3 py-3 sm:px-6 sm:py-4">
              <form onSubmit={submitQuestion}>
                <div
                  className={`flex items-end gap-2 rounded-[16px] border bg-surface p-1.5 shadow-[var(--shadow-soft)] transition-colors sm:gap-3 sm:p-2 ${
                    hasConnectionError
                      ? 'border-amber-400 dark:border-amber-500/70'
                      : 'border-border focus-within:border-bright'
                  }`}
                >
                  <label htmlFor="question-composer" className="sr-only">
                    Ask a clinical guidelines question
                  </label>
                  <textarea
                    ref={composerRef}
                    id="question-composer"
                    value={draft}
                    onChange={(event) => setDraft(event.target.value)}
                    onKeyDown={handleComposerKeyDown}
                    placeholder="Ask about a clinical guideline or source…"
                    rows={1}
                    className="max-h-36 min-h-11 min-w-0 flex-1 resize-none rounded-[12px] bg-transparent px-2.5 py-3 text-[15px] leading-5 text-foreground outline-none placeholder:text-muted-foreground sm:px-3"
                    aria-describedby="composer-hint"
                    data-testid="input-question"
                  />
                  <Button
                    type="submit"
                    size="icon"
                    disabled={!canSend}
                    className="size-11 shrink-0 rounded-[12px]"
                    aria-label={isLoading ? 'Sending question' : 'Send question'}
                    data-testid="button-send"
                  >
                    {isLoading ? (
                      <LoaderCircle size={18} className="animate-spin motion-reduce:animate-none" />
                    ) : (
                      <Send size={18} strokeWidth={1.9} />
                    )}
                  </Button>
                </div>
                <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1 px-1 pt-2 text-[11px] text-muted-foreground">
                  <span id="composer-hint">Enter to send · Shift + Enter for a new line</span>
                  {selectedCitation && (
                    <span className="inline-flex items-center gap-1 text-primary">
                      <BookOpen size={11} aria-hidden="true" />
                      Inspecting Citation [{selectedCitation.index}]
                    </span>
                  )}
                </div>
              </form>
            </div>
          </footer>
        </div>

        {/* Desktop Citation Detail Side Panel */}
        {selectedCitation && (
          <aside
            aria-label="Citation excerpt details"
            className="hidden w-80 shrink-0 border-l border-border/80 bg-surface xl:w-96 lg:block"
            data-testid="citation-detail-panel"
          >
            <CitationDetailPanel
              citation={selectedCitation}
              onClose={() => setSelectedCitation(null)}
            />
          </aside>
        )}
      </div>

      {/* Mobile Citation Detail Sheet */}
      {selectedCitation && (
        <div
          className="fixed inset-0 z-50 flex items-end lg:hidden"
          role="dialog"
          aria-modal="true"
          aria-label="Citation excerpt details"
          data-testid="mobile-citation-panel"
        >
          <button
            type="button"
            className="fixed inset-0 bg-slate-950/45 backdrop-blur-[1px]"
            aria-label="Close citation panel"
            onClick={() => setSelectedCitation(null)}
          />
          <div className="relative z-10 max-h-[82vh] w-full overflow-hidden rounded-t-[16px] border-t border-border bg-surface shadow-2xl">
            <CitationDetailPanel
              citation={selectedCitation}
              onClose={() => setSelectedCitation(null)}
            />
          </div>
        </div>
      )}
    </div>
  );
}
