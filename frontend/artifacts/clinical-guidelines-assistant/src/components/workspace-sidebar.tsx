import { useEffect, useMemo } from 'react';
import { BookOpen, Plus, ShieldCheck, X } from 'lucide-react';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Skeleton } from '@/components/ui/skeleton';
import { filterCategoriesBySupportedTopics } from '@/lib/topics';

export interface SidebarProps {
  onNewConversation: () => void;
  onSelectTopic: (prompt: string) => void;
  supportedTopics?: readonly string[] | null;
  retrievalMode?: 'legacy' | 'hybrid';
  isTopicsLoading?: boolean;
  isMobileOpen: boolean;
  onCloseMobile: () => void;
}

function SidebarBody({
  onNewConversation,
  onSelectTopic,
  supportedTopics,
  retrievalMode,
  isTopicsLoading,
  onCloseMobile,
  showCloseButton,
}: SidebarProps & { showCloseButton?: boolean }) {
  const categories = useMemo(
    () => filterCategoriesBySupportedTopics(supportedTopics).filter((category) => category.topics.length > 0),
    [supportedTopics],
  );

  const totalActive = useMemo(
    () => categories.reduce((sum, category) => sum + category.topics.length, 0),
    [categories],
  );

  return (
    <div className="flex h-full flex-col">
      <div className="border-b border-border/80 p-4">
        <div className="mb-3 flex items-center justify-between gap-2">
          <p className="text-[11px] font-semibold uppercase tracking-[0.16em] text-muted-foreground">
            Workspace
          </p>
          {showCloseButton && (
            <Button
              type="button"
              variant="ghost"
              size="icon"
              onClick={onCloseMobile}
              aria-label="Close topics sidebar"
              className="size-8"
              data-testid="button-close-drawer"
            >
              <X size={16} />
            </Button>
          )}
        </div>

        <Button
          type="button"
          variant="navy"
          onClick={() => {
            onNewConversation();
            onCloseMobile();
          }}
          className="w-full justify-start"
          data-testid="button-sidebar-new-conversation"
        >
          <Plus size={16} aria-hidden="true" />
          New conversation
        </Button>
      </div>

      <div className="flex-1 overflow-y-auto p-4">
        <div className="mb-3 flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-[0.14em] text-navy">
            <BookOpen size={13} className="text-teal" aria-hidden="true" />
            Topics
          </div>
          {!isTopicsLoading && (
            <Badge variant="teal" className="px-2 py-0.5 text-[10px]">
              {retrievalMode === 'hybrid' ? `Hybrid (${totalActive})` : `Core (${totalActive})`}
            </Badge>
          )}
        </div>

        {isTopicsLoading ? (
          <div className="space-y-3">
            <Skeleton className="h-4 w-24" />
            <Skeleton className="h-8 w-full rounded-[12px]" />
            <Skeleton className="h-8 w-5/6 rounded-[12px]" />
            <Skeleton className="h-8 w-4/5 rounded-[12px]" />
          </div>
        ) : (
          <div className="space-y-4">
            {categories.map((group) => (
              <div key={group.id}>
                <h2 className="mb-1.5 text-[11px] font-semibold uppercase tracking-[0.12em] text-muted-foreground">
                  {group.category}
                </h2>
                <div className="flex flex-col gap-1">
                  {group.topics.map((topic) => (
                    <button
                      key={topic.id}
                      type="button"
                      onClick={() => {
                        onSelectTopic(topic.prompt);
                        onCloseMobile();
                      }}
                      className="cursor-pointer rounded-[12px] px-2.5 py-2 text-left text-xs font-medium text-foreground transition-colors hover:bg-muted hover:text-primary focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-bright focus-visible:ring-offset-1"
                      data-testid={`sidebar-topic-${topic.id}`}
                    >
                      {topic.label}
                    </button>
                  ))}
                </div>
              </div>
            ))}
          </div>
        )}
      </div>

      <div className="border-t border-border/80 bg-background/60 p-4 text-xs leading-5 text-muted-foreground">
        <div className="flex items-start gap-2">
          <ShieldCheck size={14} className="mt-0.5 shrink-0 text-teal" aria-hidden="true" />
          <span>Educational guidance only. No diagnosis, prescribing, or dosing.</span>
        </div>
      </div>
    </div>
  );
}

export function Sidebar(props: SidebarProps) {
  const { isMobileOpen, onCloseMobile } = props;

  useEffect(() => {
    if (!isMobileOpen) return;
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        onCloseMobile();
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [isMobileOpen, onCloseMobile]);

  return (
    <>
      <aside
        aria-label="Conversation topics and controls"
        className="hidden w-72 shrink-0 border-r border-border/80 bg-surface/70 lg:block"
      >
        <SidebarBody {...props} />
      </aside>

      {isMobileOpen && (
        <div
          className="fixed inset-0 z-50 lg:hidden"
          role="dialog"
          aria-modal="true"
          aria-label="Topics and conversation menu"
          data-testid="mobile-sidebar-drawer"
        >
          <button
            type="button"
            className="fixed inset-0 bg-slate-950/45 backdrop-blur-[1px]"
            aria-label="Close navigation menu"
            onClick={onCloseMobile}
          />
          <aside className="relative z-10 flex h-full w-72 max-w-[85vw] flex-col border-r border-border bg-surface shadow-xl">
            <SidebarBody {...props} showCloseButton />
          </aside>
        </div>
      )}
    </>
  );
}
