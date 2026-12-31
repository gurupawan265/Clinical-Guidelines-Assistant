import { cn } from '@/lib/utils';

function Skeleton({
  className,
  ...props
}: React.HTMLAttributes<HTMLDivElement>) {
  return (
    <div
      className={cn(
        'animate-pulse rounded-[12px] bg-navy/10 motion-reduce:animate-none dark:bg-slate-700/60',
        className,
      )}
      {...props}
    />
  );
}

export { Skeleton };
