import * as React from 'react';
import { cva, type VariantProps } from 'class-variance-authority';
import { cn } from '@/lib/utils';

const badgeVariants = cva(
  'inline-flex items-center gap-1.5 whitespace-nowrap rounded-[12px] border px-2.5 py-1 text-xs font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-bright focus-visible:ring-offset-2',
  {
    variants: {
      variant: {
        default:
          'border-primary/25 bg-primary/10 text-primary dark:text-blue-300',
        navy:
          'border-navy/20 bg-navy/10 text-navy dark:border-blue-400/30 dark:bg-blue-950/60 dark:text-blue-200',
        teal:
          'border-teal/30 bg-accent text-accent-foreground',
        secondary:
          'border-border bg-muted text-secondary-foreground',
        warning:
          'border-amber-300 bg-amber-50 text-amber-900 dark:border-amber-500/40 dark:bg-amber-950/45 dark:text-amber-200',
        emergency:
          'border-red-300 bg-red-50 text-red-800 dark:border-red-500/45 dark:bg-red-950/55 dark:text-red-200',
        destructive:
          'border-navy/20 bg-navy/10 text-navy dark:border-blue-400/30 dark:bg-blue-950/60 dark:text-blue-200',
        outline:
          'border-border bg-surface text-foreground',
      },
    },
    defaultVariants: {
      variant: 'default',
    },
  },
);

export interface BadgeProps
  extends React.HTMLAttributes<HTMLDivElement>,
    VariantProps<typeof badgeVariants> {}

function Badge({ className, variant, ...props }: BadgeProps) {
  return (
    <div className={cn(badgeVariants({ variant }), className)} {...props} />
  );
}

export { Badge, badgeVariants };
