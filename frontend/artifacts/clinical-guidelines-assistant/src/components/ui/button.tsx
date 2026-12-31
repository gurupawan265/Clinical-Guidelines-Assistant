import * as React from 'react';
import { Slot } from '@radix-ui/react-slot';
import { cva, type VariantProps } from 'class-variance-authority';
import { cn } from '@/lib/utils';

const buttonVariants = cva(
  'inline-flex items-center justify-center gap-2 whitespace-nowrap rounded-[12px] text-sm font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-bright focus-visible:ring-offset-2 focus-visible:ring-offset-background disabled:pointer-events-none disabled:opacity-50 [&_svg]:pointer-events-none [&_svg]:size-4 [&_svg]:shrink-0 cursor-pointer',
  {
    variants: {
      variant: {
        default:
          'bg-primary text-primary-foreground shadow-sm hover:bg-bright active:bg-navy',
        navy:
          'bg-navy text-white shadow-sm hover:bg-primary dark:text-slate-950',
        destructive:
          'bg-navy text-white shadow-sm hover:bg-primary',
        outline:
          'border border-border bg-surface text-foreground shadow-xs hover:border-bright/60 hover:bg-background',
        secondary:
          'border border-border bg-muted text-secondary-foreground hover:border-bright/40 hover:bg-surface',
        teal:
          'border border-teal/35 bg-accent text-accent-foreground hover:border-teal hover:bg-teal/10',
        ghost:
          'border border-transparent text-muted-foreground hover:bg-muted hover:text-foreground',
        link:
          'text-primary underline-offset-4 hover:text-bright hover:underline',
      },
      size: {
        default: 'min-h-10 px-4 py-2',
        sm: 'min-h-8 rounded-[12px] px-3 text-xs',
        lg: 'min-h-11 rounded-[12px] px-6 text-base',
        icon: 'size-10',
      },
    },
    defaultVariants: {
      variant: 'default',
      size: 'default',
    },
  },
);

export interface ButtonProps
  extends React.ButtonHTMLAttributes<HTMLButtonElement>,
    VariantProps<typeof buttonVariants> {
  asChild?: boolean;
}

const Button = React.forwardRef<HTMLButtonElement, ButtonProps>(
  ({ className, variant, size, asChild = false, ...props }, ref) => {
    const Comp = asChild ? Slot : 'button';
    return (
      <Comp
        className={cn(buttonVariants({ variant, size, className }))}
        ref={ref}
        {...props}
      />
    );
  },
);
Button.displayName = 'Button';

export { Button, buttonVariants };
