import { useMemo, useState } from 'react';
import { motion } from 'framer-motion';
import { BookOpen, CircleHelp, Stethoscope } from 'lucide-react';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Card } from '@/components/ui/card';
import { topicCategories } from '@/lib/topics';

export interface EmptyStateProps {
  starterPrompts: string[];
  onPrompt: (prompt: string) => void;
}

export function EmptyState({ starterPrompts, onPrompt }: EmptyStateProps) {
  const [showAllTopics, setShowAllTopics] = useState(false);

  const totalTopicCount = useMemo(
    () => topicCategories.reduce((sum, group) => sum + group.topics.length, 0),
    [],
  );

  const displayedCategories = useMemo(
    () =>
      showAllTopics
        ? topicCategories
        : topicCategories
            .map((group) => ({
              ...group,
              topics: group.topics.filter((topic) => topic.featured),
            }))
            .filter((group) => group.topics.length > 0),
    [showAllTopics],
  );

  return (
    <motion.section
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.28, ease: 'easeOut' }}
      className="py-8 sm:py-14"
      data-testid="empty-state"
    >
      <div className="mb-6 flex items-center gap-3.5">
        <div
          className="flex size-10 shrink-0 items-center justify-center rounded-[12px] bg-navy text-white shadow-xs dark:bg-primary"
          aria-hidden="true"
        >
          <Stethoscope size={19} strokeWidth={1.8} />
        </div>
        <div className="min-w-0">
          <Badge variant="teal">Welcome</Badge>
          <p className="mt-1 text-sm text-muted-foreground">
            Ask about general clinical guidance and its sources.
          </p>
        </div>
      </div>

      <h1 className="max-w-2xl font-display text-3xl font-semibold leading-[1.14] tracking-[-0.02em] text-navy sm:text-4xl lg:text-[44px]">
        What can we help you understand?
      </h1>
      <p className="mt-4 max-w-xl text-[15px] leading-7 text-muted-foreground">
        Explore conditions, symptoms, prevention, and general guideline information. Answers include links to references returned by the service — educational information only, not diagnosis or treatment.
      </p>

      <Card className="mt-8 p-4 sm:mt-10 sm:p-6">
        <div className="mb-3.5 flex items-center gap-2 text-xs font-semibold uppercase tracking-[0.14em] text-navy">
          <CircleHelp size={15} className="text-primary" aria-hidden="true" />
          Example questions
        </div>
        <div className="flex flex-wrap gap-2.5">
          {starterPrompts.map((prompt, index) => (
            <Button
              key={prompt}
              type="button"
              variant="outline"
              onClick={() => onPrompt(prompt)}
              className="h-auto whitespace-normal px-3.5 py-2.5 text-left text-sm font-normal leading-5 text-foreground hover:border-bright hover:bg-background"
              data-testid={`button-example-question-${index}`}
            >
              {prompt}
            </Button>
          ))}
        </div>
        <p className="mt-3.5 text-xs text-muted-foreground">
          Choose a question to review or edit it before sending.
        </p>
      </Card>

      <Card className="mt-5 p-4 sm:p-6" data-testid="section-supported-topics">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-[0.14em] text-navy">
            <BookOpen size={15} className="text-teal" aria-hidden="true" />
            Topics you can explore
          </div>
          <Button
            type="button"
            variant="link"
            size="sm"
            onClick={() => setShowAllTopics((current) => !current)}
            aria-expanded={showAllTopics}
            className="h-auto min-h-0 px-1 py-0.5 text-xs font-medium text-primary hover:text-bright"
            data-testid="button-toggle-all-topics"
          >
            {showAllTopics ? 'Show fewer topics' : `View all topics (${totalTopicCount})`}
          </Button>
        </div>

        <motion.div
          layout
          transition={{ duration: 0.2, ease: 'easeOut' }}
          className="grid grid-cols-1 gap-x-6 gap-y-4 sm:grid-cols-2"
        >
          {displayedCategories.map((group) => (
            <div key={group.id} data-testid={`topic-group-${group.id}`}>
              <h2 className="mb-2 text-[11px] font-semibold uppercase tracking-[0.12em] text-muted-foreground">
                {group.category}
              </h2>
              <div className="flex flex-wrap gap-1.5">
                {group.topics.map((topic) => (
                  <Button
                    key={topic.id}
                    type="button"
                    variant="secondary"
                    size="sm"
                    onClick={() => onPrompt(topic.prompt)}
                    className="h-auto whitespace-normal px-2.5 py-1.5 text-left text-xs font-normal leading-4 text-foreground hover:border-teal hover:bg-accent hover:text-accent-foreground"
                    data-testid={`button-topic-${topic.id}`}
                  >
                    {topic.label}
                  </Button>
                ))}
              </div>
            </div>
          ))}
        </motion.div>
      </Card>
    </motion.section>
  );
}
