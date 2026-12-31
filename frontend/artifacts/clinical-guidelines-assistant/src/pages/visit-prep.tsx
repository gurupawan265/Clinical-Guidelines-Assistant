import { useEffect, useMemo, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { motion } from 'framer-motion';
import {
  AlertTriangle,
  ClipboardList,
  ExternalLink,
  FileText,
  Lock,
  Printer,
  RotateCcw,
  ShieldCheck,
  Siren,
  Trash2,
} from 'lucide-react';
import { PageHeader } from '@/components/page-header';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { Skeleton } from '@/components/ui/skeleton';
import {
  generateVisitPrepSheet,
  getHealthStatus,
  type VisitPrepResponse,
  type VisitPrepSection,
} from '@/lib/api';
import { useTheme } from '@/lib/theme';
import { SPECIALIST_BY_CATEGORY } from '@/lib/specialists';
import { filterCategoriesBySupportedTopics } from '@/lib/topics';
import { Link } from 'wouter';

const STORAGE_PREFIX = 'clinical-guidelines-visit-prep:';
const SECTION_ORDER = ['questions_to_ask', 'things_to_note', 'warning_signs'] as const;

interface StoredTopicState {
  checked: Record<string, boolean>;
  notes: string;
}

function readLocalPrepState(topic: string): StoredTopicState {
  if (!topic) return { checked: {}, notes: '' };
  try {
    const raw = localStorage.getItem(`${STORAGE_PREFIX}${topic}`);
    if (!raw) return { checked: {}, notes: '' };
    const parsed = JSON.parse(raw) as Partial<StoredTopicState>;
    return {
      checked: parsed && typeof parsed.checked === 'object' && parsed.checked ? parsed.checked : {},
      notes: typeof parsed?.notes === 'string' ? parsed.notes : '',
    };
  } catch {
    return { checked: {}, notes: '' };
  }
}

function writeLocalPrepState(topic: string, state: StoredTopicState): void {
  if (!topic) return;
  try {
    localStorage.setItem(`${STORAGE_PREFIX}${topic}`, JSON.stringify(state));
  } catch {
    // Local storage persistence is best effort.
  }
}

function isSafeHttpUrl(url: string): boolean {
  return /^https?:\/\//i.test(url.trim());
}

function SectionCard({
  section,
  checkedMap,
  onToggleItem,
}: {
  section: VisitPrepSection;
  checkedMap: Record<string, boolean>;
  onToggleItem: (itemKey: string) => void;
}) {
  const isWarning = section.key === 'warning_signs';

  return (
    <Card
      className={`print-section ${
        isWarning && section.has_evidence
          ? 'border-red-300 bg-red-50/35 dark:border-red-500/45 dark:bg-red-950/20'
          : ''
      }`}
    >
      <CardHeader className="pb-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            {isWarning ? (
              <Siren
                size={18}
                className={section.has_evidence ? 'text-red-700 dark:text-red-300' : 'text-amber-700'}
                aria-hidden="true"
              />
            ) : (
              <ClipboardList size={18} className="text-teal" aria-hidden="true" />
            )}
            <CardTitle className="text-lg text-navy">{section.title}</CardTitle>
          </div>
          {section.has_evidence ? (
            <Badge variant={isWarning ? 'emergency' : 'teal'}>
              {section.items.length} guideline item{section.items.length === 1 ? '' : 's'}
            </Badge>
          ) : (
            <Badge variant="warning">Insufficient evidence</Badge>
          )}
        </div>
      </CardHeader>

      <CardContent className="space-y-4">
        {section.has_evidence ? (
          <>
            <ul className="space-y-2.5">
              {section.items.map((item, idx) => {
                const itemKey = `${section.key}:${idx}:${item}`;
                const isChecked = Boolean(checkedMap[itemKey]);
                return (
                  <li key={itemKey}>
                    <label className="flex cursor-pointer items-start gap-3 rounded-[12px] border border-border/80 bg-background/70 p-3 transition-colors hover:border-bright/60">
                      <input
                        type="checkbox"
                        checked={isChecked}
                        onChange={() => onToggleItem(itemKey)}
                        className="mt-1 size-4 shrink-0 rounded accent-primary"
                        data-testid={`checkbox-${section.key}-${idx}`}
                      />
                      <span
                        className={`text-sm leading-6 ${
                          isChecked ? 'text-muted-foreground line-through' : 'text-foreground'
                        }`}
                      >
                        {item}
                      </span>
                    </label>
                  </li>
                );
              })}
            </ul>

            {section.sources.length > 0 && (
              <div className="border-t border-border/70 pt-3">
                <p className="mb-2 text-[11px] font-semibold uppercase tracking-[0.14em] text-muted-foreground">
                  Section citations
                </p>
                <ul className="space-y-2">
                  {section.sources.map((src, idx) => (
                    <li
                      key={`${src.url || src.title}-${idx}`}
                      className="rounded-[12px] border border-border/70 bg-surface p-3 text-xs leading-5"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span className="font-semibold text-navy">
                          [{idx + 1}] {src.title || 'Clinical Guideline Source'}
                        </span>
                        {src.url && isSafeHttpUrl(src.url) && (
                          <a
                            href={src.url}
                            target="_blank"
                            rel="noreferrer"
                            className="inline-flex items-center gap-1 font-medium text-primary hover:text-bright"
                          >
                            Source
                            <ExternalLink size={11} aria-hidden="true" />
                          </a>
                        )}
                      </div>
                      {(src.publisher || src.section_path) && (
                        <p className="mt-0.5 text-muted-foreground">
                          {[src.publisher, src.section_path].filter(Boolean).join(' · ')}
                        </p>
                      )}
                      {src.excerpt && (
                        <p className="mt-1.5 border-l-2 border-teal/40 pl-2.5 text-muted-foreground">
                          {src.excerpt}
                        </p>
                      )}
                      {src.url && isSafeHttpUrl(src.url) && (
                        <p className="mt-1 hidden break-all text-[10px] text-muted-foreground print:block">
                          {src.url}
                        </p>
                      )}
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </>
        ) : (
          <div className="flex items-start gap-2.5 rounded-[12px] border border-amber-300 bg-amber-50/50 p-3.5 text-sm leading-6 text-amber-950 dark:border-amber-500/45 dark:bg-amber-950/25 dark:text-amber-100">
            <AlertTriangle size={16} className="mt-1 shrink-0" aria-hidden="true" />
            <span>{section.message}</span>
          </div>
        )}
      </CardContent>
    </Card>
  );
}

export default function VisitPrep() {
  const { isDarkMode, toggleTheme } = useTheme();
  const [selectedTopic, setSelectedTopic] = useState('');
  const [sheet, setSheet] = useState<VisitPrepResponse | null>(null);
  const [isGenerating, setIsGenerating] = useState(false);
  const [errorMsg, setErrorMsg] = useState('');
  const [localState, setLocalState] = useState<StoredTopicState>({ checked: {}, notes: '' });

  const { data: health, isPending: isHealthPending } = useQuery({
    queryKey: ['backend-health'],
    queryFn: getHealthStatus,
    staleTime: 60_000,
    retry: false,
  });

  const supportedCategories = useMemo(
    () => filterCategoriesBySupportedTopics(health?.supported_topics).filter((c) => c.topics.length > 0),
    [health?.supported_topics],
  );

  const flatTopics = useMemo(
    () => supportedCategories.flatMap((c) => c.topics),
    [supportedCategories],
  );

  const selectedCategoryId = useMemo(() => {
    const match = supportedCategories.find((group) =>
      group.topics.some((t) => t.backendTopic === selectedTopic),
    );
    return match?.id || '';
  }, [supportedCategories, selectedTopic]);

  const recommendedSpecialist = selectedCategoryId
    ? SPECIALIST_BY_CATEGORY[selectedCategoryId]
    : undefined;

  useEffect(() => {
    if (!selectedTopic && flatTopics.length > 0) {
      setSelectedTopic(flatTopics[0].backendTopic);
    }
  }, [flatTopics, selectedTopic]);

  useEffect(() => {
    setLocalState(readLocalPrepState(selectedTopic));
  }, [selectedTopic]);

  const handleGenerate = async (topicOverride?: string) => {
    const targetTopic = topicOverride || selectedTopic;
    if (!targetTopic || isGenerating) return;
    setIsGenerating(true);
    setErrorMsg('');
    try {
      const result = await generateVisitPrepSheet(targetTopic);
      setSheet(result);
      setLocalState(readLocalPrepState(result.topic));
    } catch (err) {
      setErrorMsg(
        err instanceof Error ? err.message : 'Unable to generate the visit preparation sheet.',
      );
    } finally {
      setIsGenerating(false);
    }
  };

  const toggleItem = (itemKey: string) => {
    if (!sheet) return;
    setLocalState((prev) => {
      const next = {
        ...prev,
        checked: { ...prev.checked, [itemKey]: !prev.checked[itemKey] },
      };
      writeLocalPrepState(sheet.topic, next);
      return next;
    });
  };

  const updateNotes = (value: string) => {
    const topicKey = sheet?.topic || selectedTopic;
    setLocalState((prev) => {
      const next = { ...prev, notes: value };
      writeLocalPrepState(topicKey, next);
      return next;
    });
  };

  const clearLocalData = () => {
    const topicKey = sheet?.topic || selectedTopic;
    const empty = { checked: {}, notes: '' };
    setLocalState(empty);
    writeLocalPrepState(topicKey, empty);
  };

  return (
    <div className="flex min-h-screen flex-col bg-background text-foreground">
      <PageHeader showSession={false} isDarkMode={isDarkMode} onToggleTheme={toggleTheme} />

      <main className="mx-auto w-full max-w-4xl flex-1 space-y-6 px-4 py-8 sm:px-8 sm:py-10">
        <motion.div
          initial={{ opacity: 0, y: 10 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.25, ease: 'easeOut' }}
          className="space-y-2"
        >
          <Badge variant="teal" className="no-print">
            Grounded Checklist
          </Badge>
          <h1 className="font-display text-2xl font-semibold tracking-tight text-navy sm:text-3xl">
            Prepare for your doctor visit
          </h1>
          <p className="max-w-2xl text-sm leading-6 text-muted-foreground sm:text-base">
            Pick a supported topic to generate a printable visit checklist built strictly from retrieved public clinical guidelines — no diagnosis, dosing, or treatment plans.
          </p>
        </motion.div>

        {/* Controls (hidden when printing) */}
        <Card className="no-print">
          <CardHeader className="pb-3">
            <CardTitle className="text-base text-navy">Choose a supported topic</CardTitle>
            <CardDescription>
              {health?.retrieval_mode === 'hybrid'
                ? `${flatTopics.length} topics active on connected hybrid backend.`
                : `Showing ${flatTopics.length} core topics supported by the active backend.`}
            </CardDescription>
          </CardHeader>
          <CardContent className="flex flex-col gap-3 sm:flex-row sm:items-end">
            <div className="min-w-0 flex-1 space-y-1.5">
              <label htmlFor="visit-prep-topic" className="text-xs font-medium text-muted-foreground">
                Topic
              </label>
              {isHealthPending ? (
                <Skeleton className="h-10 w-full rounded-[12px]" />
              ) : (
                <select
                  id="visit-prep-topic"
                  value={selectedTopic}
                  onChange={(e) => setSelectedTopic(e.target.value)}
                  className="min-h-10 w-full rounded-[12px] border border-border bg-surface px-3 py-2 text-sm text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-bright"
                  data-testid="select-visit-prep-topic"
                >
                  {supportedCategories.map((group) => (
                    <optgroup key={group.id} label={group.category}>
                      {group.topics.map((topic) => (
                        <option key={topic.id} value={topic.backendTopic}>
                          {topic.label}
                        </option>
                      ))}
                    </optgroup>
                  ))}
                </select>
              )}
            </div>

            <div className="flex flex-wrap gap-2">
              <Button
                type="button"
                onClick={() => void handleGenerate()}
                disabled={!selectedTopic || isGenerating}
                data-testid="button-generate-visit-prep"
              >
                <FileText size={16} aria-hidden="true" />
                {isGenerating ? 'Generating…' : 'Generate checklist'}
              </Button>
              {sheet && (
                <Button
                  type="button"
                  variant="outline"
                  onClick={() => window.print()}
                  data-testid="button-print-visit-prep"
                >
                  <Printer size={16} aria-hidden="true" />
                  Print / Save PDF
                </Button>
              )}
            </div>
          </CardContent>
        </Card>

        {errorMsg && (
          <Card className="no-print border-amber-300 bg-amber-50/40 p-4 dark:border-amber-500/45 dark:bg-amber-950/20">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <p className="text-sm text-foreground">{errorMsg}</p>
              <Button type="button" variant="outline" size="sm" onClick={() => void handleGenerate()}>
                <RotateCcw size={14} aria-hidden="true" />
                Retry
              </Button>
            </div>
          </Card>
        )}

        {recommendedSpecialist && (
          <Card className="no-print border-teal/30 bg-accent/40 p-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="text-xs leading-5">
                <p className="font-semibold text-navy">
                  Typical specialist for {recommendedSpecialist.category}:{' '}
                  <span className="text-primary">{recommendedSpecialist.specialist}</span>
                </p>
                <p className="text-muted-foreground">{recommendedSpecialist.description}</p>
              </div>
              <Button asChild variant="outline" size="sm">
                <Link href={`/doctors?category=${recommendedSpecialist.category_id}`}>
                  View demo directory
                </Link>
              </Button>
            </div>
          </Card>
        )}

        {isGenerating && (
          <div className="no-print space-y-4">
            <Skeleton className="h-44 w-full rounded-[16px]" />
            <Skeleton className="h-44 w-full rounded-[16px]" />
            <Skeleton className="h-36 w-full rounded-[16px]" />
          </div>
        )}

        {sheet && !isGenerating && (
          <div className="space-y-5" data-testid="visit-prep-sheet">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border pb-3">
              <div>
                <p className="text-[11px] font-semibold uppercase tracking-[0.14em] text-muted-foreground">
                  Prepared Topic
                </p>
                <h2 className="font-display text-xl font-semibold text-navy">{sheet.topic}</h2>
              </div>
              <Button
                type="button"
                variant="ghost"
                size="sm"
                onClick={clearLocalData}
                className="no-print text-xs text-muted-foreground"
                data-testid="button-clear-visit-prep-notes"
              >
                <Trash2 size={13} aria-hidden="true" />
                Clear ticks &amp; notes
              </Button>
            </div>

            {SECTION_ORDER.map((key) => {
              const sec = sheet.sections[key];
              if (!sec) return null;
              return (
                <SectionCard
                  key={key}
                  section={sec}
                  checkedMap={localState.checked}
                  onToggleItem={toggleItem}
                />
              );
            })}

            {/* Private Browser-Only Notes */}
            <Card className="print-section">
              <CardHeader className="pb-3">
                <div className="flex items-center gap-2">
                  <Lock size={16} className="text-teal" aria-hidden="true" />
                  <CardTitle className="text-lg text-navy">My private notes</CardTitle>
                </div>
                <CardDescription>
                  Stored in this browser only — never sent to our server or logged.
                </CardDescription>
              </CardHeader>
              <CardContent>
                <label htmlFor="visit-prep-private-notes" className="sr-only">
                  Private notes for your doctor visit
                </label>
                <textarea
                  id="visit-prep-private-notes"
                  value={localState.notes}
                  onChange={(e) => updateNotes(e.target.value)}
                  rows={5}
                  placeholder="Write down symptom dates, questions, allergies, or current medications you want to discuss with your doctor…"
                  className="no-print w-full resize-y rounded-[12px] border border-border bg-background p-3 text-sm leading-6 text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-bright"
                  data-testid="textarea-visit-prep-notes"
                />
                <p className="hidden whitespace-pre-wrap text-sm leading-6 text-black print:block">
                  {localState.notes.trim() || 'No personal notes added.'}
                </p>
              </CardContent>
            </Card>

            <div className="rounded-[12px] border border-border bg-surface p-4 text-xs leading-6 text-muted-foreground">
              <div className="flex items-start gap-2">
                <ShieldCheck size={15} className="mt-0.5 shrink-0 text-teal" aria-hidden="true" />
                <span>{sheet.disclaimer}</span>
              </div>
            </div>
          </div>
        )}
      </main>
    </div>
  );
}
