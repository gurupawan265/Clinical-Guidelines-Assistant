import { Moon, ShieldCheck, Stethoscope, Sun } from 'lucide-react';
import { Link, useLocation } from 'wouter';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { cn } from '@/lib/utils';

export interface PageHeaderProps {
  sessionLabel?: string;
  showSession?: boolean;
  isDarkMode: boolean;
  onToggleTheme: () => void;
}

export function PageHeader({
  sessionLabel,
  showSession = true,
  isDarkMode,
  onToggleTheme,
}: PageHeaderProps) {
  const [location] = useLocation();
  const isAssistantRoute = location === '/assistant';
  const isVisitPrepRoute = location === '/visit-prep';
  const isDoctorsRoute = location.startsWith('/doctors') || location === '/dashboard';

  return (
    <header className="no-print sticky top-0 z-30 border-b border-border/80 bg-surface/80 backdrop-blur-md">
      <div className="mx-auto flex w-full max-w-[1320px] items-center justify-between gap-2 px-3 py-3 sm:gap-4 sm:px-8 sm:py-3.5 lg:px-12">
        <Link
          href="/"
          className="flex min-w-0 items-center gap-2.5 rounded-[12px] py-0.5 pr-1 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-bright focus-visible:ring-offset-2 sm:gap-3"
        >
          <div
            className="flex size-9 shrink-0 items-center justify-center rounded-[12px] bg-navy text-white shadow-xs dark:bg-primary"
            aria-hidden="true"
          >
            <Stethoscope size={18} strokeWidth={1.8} />
          </div>
          <div className="min-w-0">
            <p className="truncate font-display text-[14px] font-semibold leading-tight tracking-tight text-navy sm:text-[17px]">
              Clinical Guidelines Assistant
            </p>
            <p className="mt-0.5 hidden text-[11px] font-medium tracking-wide text-muted-foreground sm:block">
              Evidence-aware reference workspace
            </p>
          </div>
        </Link>

        <div className="flex shrink-0 items-center gap-1.5 sm:gap-3">
          <nav aria-label="Primary navigation" className="flex items-center gap-1 sm:gap-1.5">
            <Link
              href="/"
              className={cn(
                'rounded-[12px] px-2.5 py-1.5 text-xs font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-bright focus-visible:ring-offset-2 sm:px-3 sm:text-sm',
                !isAssistantRoute && !isVisitPrepRoute
                  ? 'hidden bg-muted text-navy sm:inline-flex'
                  : 'hidden text-muted-foreground hover:bg-muted hover:text-foreground sm:inline-flex',
              )}
            >
              Overview
            </Link>
            <Link
              href="/visit-prep"
              className={cn(
                'rounded-[12px] px-2.5 py-1.5 text-xs font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-bright focus-visible:ring-offset-2 sm:px-3 sm:text-sm',
                isVisitPrepRoute
                  ? 'bg-primary/10 text-primary'
                  : 'text-muted-foreground hover:bg-muted hover:text-foreground',
              )}
            >
              Visit Prep
            </Link>
            <Link
              href="/doctors"
              className={cn(
                'hidden rounded-[12px] px-2.5 py-1.5 text-xs font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-bright focus-visible:ring-offset-2 sm:inline-flex sm:px-3 sm:text-sm',
                isDoctorsRoute
                  ? 'bg-primary/10 text-primary'
                  : 'text-muted-foreground hover:bg-muted hover:text-foreground',
              )}
            >
              Doctors
            </Link>
            <Link
              href="/assistant"
              className={cn(
                'rounded-[12px] px-2.5 py-1.5 text-xs font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-bright focus-visible:ring-offset-2 sm:px-3 sm:text-sm',
                isAssistantRoute
                  ? 'hidden bg-primary/10 text-primary sm:inline-flex'
                  : 'bg-primary text-primary-foreground shadow-xs hover:bg-bright',
              )}
            >
              Assistant
            </Link>
          </nav>

          {showSession && sessionLabel && (
            <Badge variant="teal" className="hidden md:inline-flex" data-testid="text-session">
              <span className="size-1.5 rounded-full bg-teal" aria-hidden="true" />
              Session {sessionLabel}
            </Badge>
          )}

          <Button
            type="button"
            variant="outline"
            size="icon"
            onClick={onToggleTheme}
            aria-label={isDarkMode ? 'Switch to light mode' : 'Switch to dark mode'}
            title={isDarkMode ? 'Switch to light mode' : 'Switch to dark mode'}
            data-testid="button-theme-toggle"
          >
            {isDarkMode ? <Sun size={16} strokeWidth={1.8} /> : <Moon size={16} strokeWidth={1.8} />}
          </Button>
        </div>
      </div>

      <div className="border-t border-border/70 bg-background/85">
        <div
          className="mx-auto flex max-w-[1320px] items-center gap-2 px-3 py-2 text-xs leading-5 text-muted-foreground sm:px-8 lg:px-12"
          data-testid="status-disclaimer"
        >
          <ShieldCheck size={14} className="shrink-0 text-teal" strokeWidth={2} aria-hidden="true" />
          <span>General information only — not medical advice.</span>
        </div>
      </div>
    </header>
  );
}
