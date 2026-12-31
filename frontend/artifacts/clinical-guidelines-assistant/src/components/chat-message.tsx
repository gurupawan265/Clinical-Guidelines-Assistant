import { useState } from 'react';
import { motion } from 'framer-motion';
import {
  AlertTriangle,
  BookOpen,
  Check,
  CheckCircle2,
  Copy,
  Info,
  RotateCcw,
  Siren,
  Stethoscope,
} from 'lucide-react';
import { MarkdownContent } from '@/components/markdown-content';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Card } from '@/components/ui/card';
import { Skeleton } from '@/components/ui/skeleton';
import type { ChatRoute, ChatSource } from '@/lib/api';
import { cn } from '@/lib/utils';

export type ChatMessage =
  | { id: string; role: 'user'; content: string }
  | { id: string; role: 'assistant'; content: string; route: ChatRoute; sources: ChatSource[] }
  | { id: string; role: 'error'; content: string; retryPrompt?: string };

export interface SelectedCitation {
  messageId: string;
  index: number;
  source: ChatSource;
}

function isSafetyOrEvidenceRefusal(content: string, route: ChatRoute): boolean {
  if (route === 'out-of-scope') return true;
  const lowered = content.toLowerCase();
  return (
    lowered.includes('blocked because it contains specific medication dosages') ||
    lowered.includes("don't have enough relevant information in my clinical guideline sources")
  );
}

function routeStatus(route: ChatRoute, content: string) {
  if (route === 'emergency') {
    return {
      kind: 'emergency' as const,
      label: 'Urgent-care alert',
      badgeVariant: 'emergency' as const,
      cardClassName: 'border-red-300 bg-red-50/45 dark:border-red-500/50 dark:bg-red-950/25',
      markClassName:
        'border-red-300 bg-red-50 text-red-700 dark:border-red-500/50 dark:bg-red-950/60 dark:text-red-200',
      footerText:
        'If you may be in immediate danger, contact emergency services (112 or local number) immediately.',
      icon: Siren,
    };
  }
  if (isSafetyOrEvidenceRefusal(content, route)) {
    return {
      kind: 'refusal' as const,
      label: route === 'out-of-scope' ? 'Declined (out of scope)' : 'Insufficient evidence / blocked',
      badgeVariant: 'warning' as const,
      cardClassName: 'border-amber-300 bg-amber-50/40 dark:border-amber-500/45 dark:bg-amber-950/20',
      markClassName:
        'border-amber-300 bg-amber-50 text-amber-800 dark:border-amber-500/45 dark:bg-amber-950/50 dark:text-amber-200',
      footerText:
        'This assistant cannot answer outside verified public guidelines or provide personalized medical advice.',
      icon: AlertTriangle,
    };
  }
  return {
    kind: 'normal' as const,
    label: 'General information',
    badgeVariant: 'teal' as const,
    cardClassName: 'border-border bg-surface',
    markClassName: 'border-teal/35 bg-accent text-accent-foreground',
    footerText:
      'General information only — not medical advice. Inspect cited passages and consult a healthcare professional.',
    icon: CheckCircle2,
  };
}

export function CitationCards({
  sources,
  messageId,
  selectedCitation,
  onSelectCitation,
}: {
  sources: ChatSource[];
  messageId: string;
  selectedCitation: SelectedCitation | null;
  onSelectCitation: (citation: SelectedCitation) => void;
}) {
  if (sources.length === 0) {
    return null;
  }

  return (
    <div className="mt-5 border-t border-border/80 pt-4" data-testid={`sources-card-${messageId}`}>
      <div className="mb-2.5 flex items-center gap-2">
        <BookOpen size={14} className="shrink-0 text-teal" aria-hidden="true" />
        <p className="font-display text-xs font-semibold uppercase tracking-[0.14em] text-navy">
          Citations ({sources.length})
        </p>
      </div>

      <div className="grid grid-cols-1 gap-2 sm:grid-cols-2" data-testid={`list-sources-${messageId}`}>
        {sources.map((source, index) => {
          const isSelected =
            selectedCitation?.messageId === messageId && selectedCitation.index === index + 1;

          return (
            <button
              key={`${source.url || source.title}-${index}`}
              type="button"
              onClick={() => onSelectCitation({ messageId, index: index + 1, source })}
              className={cn(
                'flex w-full cursor-pointer items-start gap-2.5 rounded-[12px] border bg-background/80 p-3 text-left transition-colors hover:border-bright hover:bg-background focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-bright focus-visible:ring-offset-2',
                isSelected ? 'border-bright ring-1 ring-bright/30' : 'border-border',
              )}
              aria-pressed={isSelected}
              data-testid={`button-citation-${messageId}-${index}`}
            >
              <span className="mt-0.5 flex size-6 shrink-0 items-center justify-center rounded-[8px] bg-navy text-xs font-semibold text-white dark:bg-primary">
                {index + 1}
              </span>
              <span className="min-w-0 flex-1">
                <span className="block truncate text-xs font-semibold text-navy">
                  {source.title || 'Clinical Guideline Source'}
                </span>
                {(source.publisher || source.section_path) && (
                  <span className="mt-0.5 block truncate text-[11px] text-muted-foreground">
                    {[source.publisher, source.section_path].filter(Boolean).join(' · ')}
                  </span>
                )}
                <span className="mt-1 block text-[11px] font-medium text-primary">
                  Inspect excerpt
                </span>
              </span>
            </button>
          );
        })}
      </div>
    </div>
  );
}

export function MessageItem({
  message,
  selectedCitation,
  onSelectCitation,
  onRetry,
}: {
  message: ChatMessage;
  selectedCitation: SelectedCitation | null;
  onSelectCitation: (citation: SelectedCitation) => void;
  onRetry?: (errorId: string, prompt: string) => void;
}) {
  const [copied, setCopied] = useState(false);

  if (message.role === 'user') {
    return (
      <motion.article
        initial={{ opacity: 0, y: 8 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.2, ease: 'easeOut' }}
        data-testid={`message-user-${message.id}`}
      >
        <Card className="bg-surface p-4 sm:p-5">
          <div className="grid grid-cols-[32px_minmax(0,1fr)] gap-3 sm:gap-4">
            <div
              className="flex size-8 items-center justify-center rounded-[12px] border border-border bg-background text-[11px] font-semibold uppercase tracking-wider text-navy"
              aria-hidden="true"
            >
              You
            </div>
            <div className="min-w-0">
              <p className="mb-1 text-[11px] font-semibold uppercase tracking-[0.14em] text-muted-foreground">
                Your question
              </p>
              <p className="whitespace-pre-wrap break-words text-[15px] leading-7 text-foreground">
                {message.content}
              </p>
            </div>
          </div>
        </Card>
      </motion.article>
    );
  }

  if (message.role === 'error') {
    return (
      <motion.article
        initial={{ opacity: 0, y: 8 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.2, ease: 'easeOut' }}
        data-testid={`message-error-${message.id}`}
      >
        <Card className="border-amber-300 bg-amber-50/40 p-4 dark:border-amber-500/45 dark:bg-amber-950/20 sm:p-5">
          <div className="grid grid-cols-[32px_minmax(0,1fr)] gap-3 sm:gap-4">
            <div
              className="flex size-8 items-center justify-center rounded-[12px] border border-amber-300 bg-amber-50 text-amber-800 dark:border-amber-500/40 dark:bg-amber-950/45 dark:text-amber-200"
              aria-hidden="true"
            >
              <Info size={16} />
            </div>
            <div className="min-w-0">
              <p className="mb-1 text-[11px] font-semibold uppercase tracking-[0.14em] text-amber-800 dark:text-amber-200">
                Request failed
              </p>
              <p className="break-words text-sm leading-6 text-foreground">{message.content}</p>
              {message.retryPrompt && onRetry && (
                <div className="mt-3">
                  <Button
                    type="button"
                    variant="outline"
                    size="sm"
                    onClick={() => onRetry(message.id, message.retryPrompt!)}
                    data-testid={`button-retry-${message.id}`}
                  >
                    <RotateCcw size={14} aria-hidden="true" />
                    Retry question
                  </Button>
                </div>
              )}
            </div>
          </div>
        </Card>
      </motion.article>
    );
  }

  const status = routeStatus(message.route, message.content);
  const StatusIcon = status.icon;

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(message.content);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      // Clipboard write unavailable.
    }
  };

  return (
    <motion.article
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.22, ease: 'easeOut' }}
      data-testid={`message-assistant-${message.id}`}
    >
      <Card className={cn('p-4 sm:p-6', status.cardClassName)}>
        <div className="grid grid-cols-[32px_minmax(0,1fr)] gap-3 sm:gap-4">
          <div
            className={`flex size-8 items-center justify-center rounded-[12px] border ${status.markClassName}`}
            aria-hidden="true"
          >
            <StatusIcon size={15} strokeWidth={1.9} />
          </div>

          <div className="min-w-0">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-2">
                <p className="text-[11px] font-semibold uppercase tracking-[0.14em] text-muted-foreground">
                  Guidelines assistant
                </p>
                <Badge variant={status.badgeVariant} data-testid={`status-route-${message.id}`}>
                  <StatusIcon size={12} strokeWidth={2} aria-hidden="true" />
                  {status.label}
                </Badge>
              </div>

              <Button
                type="button"
                variant="ghost"
                size="sm"
                onClick={handleCopy}
                aria-label={copied ? 'Response copied' : 'Copy response'}
                className="h-8 min-h-8 gap-1.5 px-2.5 text-xs"
                data-testid={`button-copy-${message.id}`}
              >
                {copied ? <Check size={13} className="text-teal" aria-hidden="true" /> : <Copy size={13} aria-hidden="true" />}
                {copied ? 'Copied' : 'Copy'}
              </Button>
            </div>

            <div
              className="message-copy text-[15px] leading-7 text-foreground sm:text-base sm:leading-7"
              data-testid={`text-answer-${message.id}`}
            >
              <MarkdownContent content={message.content} />
            </div>

            {status.kind === 'normal' && (
              <CitationCards
                sources={message.sources}
                messageId={message.id}
                selectedCitation={selectedCitation}
                onSelectCitation={onSelectCitation}
              />
            )}

            <p className="mt-4 text-xs leading-5 text-muted-foreground">{status.footerText}</p>
          </div>
        </div>
      </Card>
    </motion.article>
  );
}

export function LoadingMessage() {
  return (
    <Card className="p-4 sm:p-6" data-testid="status-loading">
      <div className="grid grid-cols-[32px_minmax(0,1fr)] gap-3 sm:gap-4">
        <div
          className="flex size-8 items-center justify-center rounded-[12px] bg-navy text-white dark:bg-primary"
          aria-hidden="true"
        >
          <Stethoscope size={15} strokeWidth={1.8} />
        </div>
        <div className="min-w-0 space-y-3">
          <div className="flex items-center justify-between gap-2">
            <p className="text-[11px] font-semibold uppercase tracking-[0.14em] text-muted-foreground">
              Guidelines assistant
            </p>
            <span className="text-xs font-medium text-teal">Checking safety &amp; retrieving sources…</span>
          </div>
          <div className="space-y-2.5">
            <Skeleton className="h-4 w-5/6" />
            <Skeleton className="h-4 w-full" />
            <Skeleton className="h-4 w-2/3" />
          </div>
          <div className="grid grid-cols-1 gap-2 pt-2 sm:grid-cols-2">
            <Skeleton className="h-14 rounded-[12px]" />
            <Skeleton className="h-14 rounded-[12px]" />
          </div>
        </div>
      </div>
    </Card>
  );
}
