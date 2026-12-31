import { useMemo } from 'react';
import { useQuery } from '@tanstack/react-query';
import { motion } from 'framer-motion';
import {
  ArrowRight,
  BookCheck,
  BookOpen,
  ExternalLink,
  FileText,
  Filter,
  HelpCircle,
  Library,
  MessageSquare,
  Search,
  ShieldAlert,
  ShieldCheck,
} from 'lucide-react';
import { Link } from 'wouter';
import { PageHeader } from '@/components/page-header';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { Skeleton } from '@/components/ui/skeleton';
import { getHealthStatus } from '@/lib/api';
import { useTheme } from '@/lib/theme';
import { filterCategoriesBySupportedTopics, LEGACY_SUPPORTED_TOPICS } from '@/lib/topics';

const sectionReveal = {
  initial: { opacity: 0, y: 14 },
  whileInView: { opacity: 1, y: 0 },
  viewport: { once: true, amount: 0.15 },
  transition: { duration: 0.35, ease: 'easeOut' as const },
};

const capabilities = [
  {
    icon: FileText,
    title: 'Source-backed summaries',
    description:
      'Answers are grounded in indexed public-health documents and display clickable reference links alongside the summary.',
  },
  {
    icon: MessageSquare,
    title: 'Multi-turn follow-ups',
    description:
      'Follow-up questions preserve session context and pass through safety routing again before retrieval runs.',
  },
  {
    icon: ShieldAlert,
    title: 'Emergency & scope routing',
    description:
      'Detects urgent crisis and emergency phrasing immediately and declines requests for personal diagnosis or dosing.',
  },
  {
    icon: Filter,
    title: 'Evidence & dosage gates',
    description:
      'Declines to answer when retrieved passages fall below relevance thresholds and filters medication dosage instructions.',
  },
] as const;

const workflowSteps = [
  {
    step: '01',
    icon: HelpCircle,
    title: 'Question',
    description: 'Enter a general health question in the assistant workspace or pick an active topic below.',
  },
  {
    step: '02',
    icon: ShieldCheck,
    title: 'Safety check',
    description: 'Deterministic emergency backstop and classifier verify whether urgent help or refusal applies.',
  },
  {
    step: '03',
    icon: Search,
    title: 'Guideline search',
    description: 'Searches indexed clinical guideline sections and checks similarity and keyword grounding.',
  },
  {
    step: '04',
    icon: BookCheck,
    title: 'Cited answer',
    description: 'Synthesizes an educational explanation with source links, dosage guardrails, and a medical disclaimer.',
  },
] as const;

const contentSources = [
  {
    name: 'World Health Organization (WHO)',
    detail: 'Public fact sheets covering respiratory, cardiovascular, infectious, metabolic, and neurological health.',
  },
  {
    name: 'MedlinePlus (NIH / NLM)',
    detail: 'Consumer health reference pages from the U.S. National Library of Medicine.',
  },
  {
    name: 'NIDDK (NIH)',
    detail: 'Educational digestive and kidney disease pages from the National Institute of Diabetes and Digestive and Kidney Diseases.',
  },
] as const;

export default function Landing() {
  const { isDarkMode, toggleTheme } = useTheme();

  const { data: health, isPending } = useQuery({
    queryKey: ['backend-health'],
    queryFn: getHealthStatus,
    staleTime: 60_000,
    retry: false,
  });

  const supportedCategories = useMemo(
    () => filterCategoriesBySupportedTopics(health?.supported_topics),
    [health?.supported_topics],
  );

  const activeTopicCount = useMemo(
    () => supportedCategories.reduce((sum, category) => sum + category.topics.length, 0),
    [supportedCategories],
  );

  const retrievalModeLabel =
    health?.retrieval_mode === 'hybrid'
      ? `Hybrid retrieval active (${activeTopicCount} topics available)`
      : health?.retrieval_mode === 'legacy'
        ? `Standard retrieval active (${activeTopicCount} core topics available)`
        : `Showing ${LEGACY_SUPPORTED_TOPICS.length} core topics verified on standard deployment`;

  return (
    <div id="top" className="flex min-h-screen flex-col bg-background text-foreground">
      <PageHeader showSession={false} isDarkMode={isDarkMode} onToggleTheme={toggleTheme} />

      <main className="flex-1">
        {/* 1. Hero */}
        <motion.section
          initial={{ opacity: 0, y: 12 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.35, ease: 'easeOut' }}
          className="border-b border-border/70 bg-surface/50"
        >
          <div className="mx-auto grid w-full max-w-[1320px] grid-cols-1 items-center gap-8 px-4 py-10 sm:px-8 sm:py-14 lg:grid-cols-12 lg:gap-12 lg:px-12 lg:py-16">
            <div className="space-y-6 lg:col-span-6">
              <Badge variant="teal">Educational Clinical Reference</Badge>
              <h1 className="font-display text-3xl font-semibold tracking-tight text-navy sm:text-4xl lg:text-[42px] lg:leading-[1.15]">
                Evidence-aware clinical guideline answers, clearly cited.
              </h1>
              <p className="max-w-xl text-base leading-7 text-muted-foreground">
                Ask general health questions grounded in public clinical guidelines, backed by automatic safety checks and verifiable references.
              </p>
              <div className="flex flex-col gap-3 pt-1 sm:flex-row sm:items-center">
                <Button asChild size="lg" className="w-full sm:w-auto">
                  <Link href="/assistant">
                    Ask a question
                    <ArrowRight size={16} aria-hidden="true" />
                  </Link>
                </Button>
                <Button asChild variant="outline" size="lg" className="w-full sm:w-auto">
                  <a href="#topics">
                    <BookOpen size={16} aria-hidden="true" />
                    Explore topics
                  </a>
                </Button>
              </div>
            </div>

            <div className="lg:col-span-6">
              <Card
                className="overflow-hidden border-border/90"
                aria-label="Example preview of an assistant conversation"
              >
                <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border bg-muted/60 px-4 py-3 sm:px-5">
                  <div className="flex items-center gap-2">
                    <Badge variant="navy">Example preview</Badge>
                    <span className="text-xs text-muted-foreground">Illustrative sample output</span>
                  </div>
                  <Badge variant="teal">Cited summary</Badge>
                </div>

                <CardContent className="space-y-4 p-4 sm:p-6">
                  <div className="ml-auto max-w-[85%] rounded-[12px] bg-navy px-4 py-2.5 text-sm text-white dark:bg-primary">
                    What are common symptoms of asthma?
                  </div>

                  <div className="space-y-3 rounded-[12px] border border-border bg-background/70 p-4">
                    <div className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
                      <span className="font-semibold text-navy">Guideline Assistant</span>
                      <span aria-hidden="true">&middot;</span>
                      <span className="inline-flex items-center gap-1 text-teal">
                        <ShieldCheck size={13} aria-hidden="true" />
                        General information only
                      </span>
                    </div>
                    <p className="text-sm leading-6 text-foreground">
                      Common symptoms include coughing (often worse at night or with exercise), wheezing, shortness of breath, and chest tightness. Symptoms can vary in severity and may worsen during respiratory infections or allergen exposure.
                    </p>
                    <div className="flex flex-wrap items-center gap-2 border-t border-border/70 pt-3">
                      <span className="text-xs font-medium text-muted-foreground">Sources:</span>
                      <span className="inline-flex items-center gap-1 rounded-[12px] border border-teal/30 bg-accent px-2.5 py-1 text-xs font-medium text-accent-foreground">
                        WHO — Asthma Fact Sheet
                        <ExternalLink size={11} aria-hidden="true" />
                      </span>
                    </div>
                  </div>
                </CardContent>
              </Card>
            </div>
          </div>
        </motion.section>

        {/* 2. What you can do */}
        <motion.section {...sectionReveal} className="mx-auto w-full max-w-[1320px] px-4 py-12 sm:px-8 sm:py-16 lg:px-12">
          <div className="mb-8 max-w-2xl space-y-2">
            <h2 className="font-display text-2xl font-semibold tracking-tight text-navy sm:text-3xl">
              What you can do
            </h2>
            <p className="text-sm leading-6 text-muted-foreground sm:text-base">
              Built to explain public reference material while staying within strict educational safety limits.
            </p>
          </div>

          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
            {capabilities.map(({ icon: Icon, title, description }) => (
              <Card key={title} className="h-full">
                <CardHeader className="pb-3">
                  <div className="mb-3 flex size-10 items-center justify-center rounded-[12px] bg-primary/10 text-primary">
                    <Icon size={20} strokeWidth={1.8} aria-hidden="true" />
                  </div>
                  <CardTitle className="text-base text-navy">{title}</CardTitle>
                </CardHeader>
                <CardContent>
                  <p className="text-sm leading-6 text-muted-foreground">{description}</p>
                </CardContent>
              </Card>
            ))}
          </div>
        </motion.section>

        {/* 3. How it works */}
        <motion.section
          {...sectionReveal}
          className="border-y border-border/70 bg-surface/60"
        >
          <div className="mx-auto w-full max-w-[1320px] px-4 py-12 sm:px-8 sm:py-16 lg:px-12">
            <div className="mb-8 max-w-2xl space-y-2">
              <h2 className="font-display text-2xl font-semibold tracking-tight text-navy sm:text-3xl">
                How it works
              </h2>
              <p className="text-sm leading-6 text-muted-foreground sm:text-base">
                Every request passes through four structured stages before returning an educational summary.
              </p>
            </div>

            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
              {workflowSteps.map(({ step, icon: Icon, title, description }) => (
                <Card key={step} className="h-full">
                  <CardHeader className="pb-3">
                    <div className="mb-3 flex items-center justify-between">
                      <Badge variant="navy">Step {step}</Badge>
                      <Icon size={18} className="text-teal" strokeWidth={1.8} aria-hidden="true" />
                    </div>
                    <CardTitle className="text-base text-navy">{title}</CardTitle>
                  </CardHeader>
                  <CardContent>
                    <p className="text-sm leading-6 text-muted-foreground">{description}</p>
                  </CardContent>
                </Card>
              ))}
            </div>
          </div>
        </motion.section>

        {/* 4. Topics */}
        <motion.section
          id="topics"
          {...sectionReveal}
          className="mx-auto w-full max-w-[1320px] scroll-mt-24 px-4 py-12 sm:px-8 sm:py-16 lg:px-12"
        >
          <div className="mb-8 flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
            <div className="max-w-2xl space-y-2">
              <h2 className="font-display text-2xl font-semibold tracking-tight text-navy sm:text-3xl">
                Topics
              </h2>
              <p className="text-sm leading-6 text-muted-foreground sm:text-base">
                Organized across the 8 reference categories. Only topics the connected backend can answer right now are shown as links to the assistant.
              </p>
            </div>

            {isPending ? (
              <Skeleton className="h-7 w-56 rounded-[12px]" />
            ) : (
              <Badge variant="teal" className="w-fit whitespace-normal text-left">
                {retrievalModeLabel}
              </Badge>
            )}
          </div>

          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
            {supportedCategories.map((category) => (
              <Card key={category.id} className="flex h-full flex-col">
                <CardHeader className="pb-3">
                  <div className="flex items-center justify-between gap-2">
                    <CardTitle className="text-base text-navy">{category.category}</CardTitle>
                    {!isPending && (
                      <Badge variant={category.topics.length > 0 ? 'default' : 'secondary'}>
                        {category.topics.length} active
                      </Badge>
                    )}
                  </div>
                </CardHeader>

                <CardContent className="flex-1">
                  {isPending ? (
                    <div className="flex flex-wrap gap-2">
                      <Skeleton className="h-7 w-20 rounded-[12px]" />
                      <Skeleton className="h-7 w-24 rounded-[12px]" />
                    </div>
                  ) : category.topics.length > 0 ? (
                    <div className="flex flex-wrap gap-2">
                      {category.topics.map((topic) => (
                        <Link
                          key={topic.id}
                          href={`/assistant?prompt=${encodeURIComponent(topic.prompt)}`}
                          className="inline-flex min-h-8 items-center rounded-[12px] border border-border bg-background px-3 py-1 text-xs font-medium text-foreground transition-colors hover:border-bright hover:bg-primary/5 hover:text-primary focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-bright focus-visible:ring-offset-2"
                        >
                          {topic.label}
                        </Link>
                      ))}
                    </div>
                  ) : (
                    <p className="text-xs leading-5 text-muted-foreground">
                      Not active on the current backend configuration. Available when hybrid retrieval is enabled.
                    </p>
                  )}
                </CardContent>
              </Card>
            ))}
          </div>
        </motion.section>

        {/* 5. Safety and sources */}
        <motion.section
          {...sectionReveal}
          className="border-t border-border/70 bg-surface/60"
        >
          <div className="mx-auto w-full max-w-[1320px] px-4 py-12 sm:px-8 sm:py-16 lg:px-12">
            <div className="mb-8 max-w-2xl space-y-2">
              <h2 className="font-display text-2xl font-semibold tracking-tight text-navy sm:text-3xl">
                Safety and sources
              </h2>
              <p className="text-sm leading-6 text-muted-foreground sm:text-base">
                Transparent content provenance and safety boundaries are part of every response.
              </p>
            </div>

            <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
              <Card>
                <CardHeader>
                  <div className="flex items-center gap-2.5">
                    <div className="flex size-9 items-center justify-center rounded-[12px] bg-teal/15 text-teal">
                      <Library size={18} strokeWidth={1.8} aria-hidden="true" />
                    </div>
                    <div>
                      <CardTitle className="text-lg text-navy">Public-health reference sources</CardTitle>
                      <CardDescription>Used for educational retrieval without implying endorsement</CardDescription>
                    </div>
                  </div>
                </CardHeader>
                <CardContent className="space-y-4">
                  <ul className="space-y-3">
                    {contentSources.map((source) => (
                      <li key={source.name} className="rounded-[12px] border border-border/80 bg-background/70 p-3.5">
                        <p className="text-sm font-semibold text-navy">{source.name}</p>
                        <p className="mt-1 text-xs leading-5 text-muted-foreground">{source.detail}</p>
                      </li>
                    ))}
                  </ul>
                  <p className="text-xs leading-5 text-muted-foreground">
                    Attribution reflects document provenance only. WHO, NIH, MedlinePlus, and NIDDK do not endorse, sponsor, or review outputs generated by this application.
                  </p>
                </CardContent>
              </Card>

              <Card>
                <CardHeader>
                  <div className="flex items-center gap-2.5">
                    <div className="flex size-9 items-center justify-center rounded-[12px] bg-primary/10 text-primary">
                      <ShieldCheck size={18} strokeWidth={1.8} aria-hidden="true" />
                    </div>
                    <div>
                      <CardTitle className="text-lg text-navy">Clinical safety safeguards</CardTitle>
                      <CardDescription>Educational boundaries enforced before and after generation</CardDescription>
                    </div>
                  </div>
                </CardHeader>
                <CardContent className="space-y-4">
                  <div className="rounded-[12px] border border-red-300 bg-red-50/90 p-3.5 dark:border-red-500/45 dark:bg-red-950/40">
                    <div className="mb-1 flex items-center gap-2">
                      <Badge variant="emergency">Emergency Routing</Badge>
                    </div>
                    <p className="text-xs leading-5 text-red-900 dark:text-red-100">
                      Messages describing acute emergency symptoms trigger immediate emergency guidance to call <strong>112</strong> or local emergency services, and self-harm messages surface crisis helpline numbers (Tele-MANAS: <strong>14416</strong> / <strong>1800-891-4416</strong>).
                    </p>
                  </div>

                  <ul className="space-y-2.5 text-sm leading-6 text-muted-foreground">
                    <li className="flex items-start gap-2">
                      <span className="mt-2 size-1.5 shrink-0 rounded-full bg-teal" aria-hidden="true" />
                      <span>Refuses personal diagnosis, prescribing, and treatment selection (`out-of-scope`).</span>
                    </li>
                    <li className="flex items-start gap-2">
                      <span className="mt-2 size-1.5 shrink-0 rounded-full bg-teal" aria-hidden="true" />
                      <span>Evidence gate abstains when indexed passages lack sufficient similarity or keyword grounding.</span>
                    </li>
                    <li className="flex items-start gap-2">
                      <span className="mt-2 size-1.5 shrink-0 rounded-full bg-teal" aria-hidden="true" />
                      <span>Output guardrail blocks medication dosage units while preserving general dietary references.</span>
                    </li>
                  </ul>
                </CardContent>
              </Card>
            </div>
          </div>
        </motion.section>
      </main>

      {/* 6. Footer with the medical disclaimer */}
      <footer className="border-t border-border bg-surface">
        <div className="mx-auto flex w-full max-w-[1320px] flex-col gap-6 px-4 py-8 sm:px-8 lg:flex-row lg:items-center lg:justify-between lg:px-12">
          <div className="max-w-3xl space-y-2">
            <p className="font-display text-sm font-semibold text-navy">Medical Disclaimer</p>
            <p className="text-xs leading-6 text-muted-foreground">
              Clinical Guidelines Assistant provides general educational health information based on public reference materials. It does not diagnose medical conditions, recommend personalized treatments, calculate medication dosages, or replace consultation with a qualified healthcare professional. In an emergency, call 112 or your local emergency services immediately.
            </p>
          </div>

          <div className="flex shrink-0 flex-wrap items-center gap-3">
            <Button asChild size="sm">
              <Link href="/assistant">Open assistant</Link>
            </Button>
            <Button asChild variant="outline" size="sm">
              <Link href="/visit-prep">Prepare for a visit</Link>
            </Button>
            <Button asChild variant="outline" size="sm">
              <a href="#top">Back to top</a>
            </Button>
          </div>
        </div>
      </footer>
    </div>
  );
}
