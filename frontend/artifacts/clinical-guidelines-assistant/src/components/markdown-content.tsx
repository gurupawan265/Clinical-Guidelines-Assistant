import type { Components } from 'react-markdown';
import Markdown from 'react-markdown';
import remarkGfm from 'remark-gfm';

const ALLOWED_PROTOCOLS = new Set(['http:', 'https:', 'mailto:']);

/**
 * Validates Markdown link destinations against an allowlist of safe schemes and relative paths.
 * Rejects javascript:, data:, vbscript:, protocol-relative (//), control chars, and malformed URLs.
 */
export function sanitizeMarkdownUrl(rawUrl: string): string | null {
  const trimmed = rawUrl.trim();
  if (!trimmed || /[\u0000-\u001F\u007F]/.test(trimmed)) {
    return null;
  }

  if (trimmed.startsWith('#')) {
    return trimmed;
  }

  if (trimmed.startsWith('/')) {
    return trimmed.startsWith('//') || trimmed.startsWith('/\\') ? null : trimmed;
  }

  const compact = trimmed.replace(/\s+/g, '');
  if (!/^[a-zA-Z][a-zA-Z\d+.-]*:/.test(compact)) {
    return null;
  }

  try {
    const parsed = new URL(trimmed);
    const protocol = parsed.protocol.toLowerCase();
    if (!ALLOWED_PROTOCOLS.has(protocol)) {
      return null;
    }
    if ((protocol === 'http:' || protocol === 'https:') && (!/^https?:\/\//i.test(trimmed) || !parsed.hostname)) {
      return null;
    }
    if (protocol === 'mailto:' && !parsed.pathname) {
      return null;
    }
    return trimmed;
  } catch {
    return null;
  }
}

const markdownComponents: Components = {
  h1: ({ children }) => (
    <h1 className="mt-6 mb-3 font-display text-2xl font-semibold leading-tight tracking-tight text-navy first:mt-0">
      {children}
    </h1>
  ),
  h2: ({ children }) => (
    <h2 className="mt-6 mb-2.5 font-display text-xl font-semibold leading-snug tracking-tight text-navy first:mt-0">
      {children}
    </h2>
  ),
  h3: ({ children }) => (
    <h3 className="mt-5 mb-2 font-display text-base font-semibold leading-snug text-navy first:mt-0 sm:text-[17px]">
      {children}
    </h3>
  ),
  h4: ({ children }) => (
    <h4 className="mt-4 mb-1.5 font-sans text-sm font-semibold leading-snug text-foreground first:mt-0 sm:text-base">
      {children}
    </h4>
  ),
  h5: ({ children }) => (
    <h5 className="mt-4 mb-1.5 font-sans text-sm font-semibold leading-snug text-foreground first:mt-0">
      {children}
    </h5>
  ),
  h6: ({ children }) => (
    <h6 className="mt-4 mb-1.5 font-sans text-sm font-semibold leading-snug text-muted-foreground first:mt-0">
      {children}
    </h6>
  ),
  p: ({ children }) => (
    <p className="leading-7 [li_&]:my-1.5 [li_&]:first:mt-0 [li_&]:last:mb-0">{children}</p>
  ),
  strong: ({ children }) => <strong className="font-semibold text-foreground">{children}</strong>,
  em: ({ children }) => <em className="italic">{children}</em>,
  del: ({ children }) => <del className="line-through opacity-80">{children}</del>,
  ul: ({ children }) => (
    <ul className="my-3.5 list-disc space-y-1.5 pl-5 sm:pl-6 first:mt-0 last:mb-0">{children}</ul>
  ),
  ol: ({ children, start }) => (
    <ol start={start} className="my-3.5 list-decimal space-y-1.5 pl-5 sm:pl-6 first:mt-0 last:mb-0">
      {children}
    </ol>
  ),
  li: ({ children }) => (
    <li className="leading-7 marker:text-primary">{children}</li>
  ),
  blockquote: ({ children }) => (
    <blockquote className="my-4 rounded-[12px] border-l-4 border-teal bg-background px-4 py-3 text-foreground first:mt-0 last:mb-0">
      {children}
    </blockquote>
  ),
  pre: ({ children }) => (
    <div className="my-4 overflow-hidden rounded-[12px] border border-border bg-background first:mt-0 last:mb-0">
      <pre className="overflow-x-auto p-3.5 text-[13px] leading-6 text-foreground font-mono">
        {children}
      </pre>
    </div>
  ),
  code: ({ className, children }) => {
    const isBlockCode = Boolean(className?.includes('language-'));
    return (
      <code
        className={
          isBlockCode
            ? 'font-mono'
            : 'rounded-[6px] border border-border bg-muted px-1.5 py-0.5 text-[0.875em] text-navy font-mono [pre_&]:rounded-none [pre_&]:border-0 [pre_&]:bg-transparent [pre_&]:p-0 [pre_&]:text-inherit'
        }
      >
        {children}
      </code>
    );
  },
  table: ({ children }) => (
    <div className="my-4 w-full max-w-full overflow-x-auto rounded-[12px] border border-border bg-surface first:mt-0 last:mb-0">
      <table className="w-full border-collapse text-left text-sm leading-6">{children}</table>
    </div>
  ),
  thead: ({ children }) => (
    <thead className="border-b border-border bg-muted/70">
      {children}
    </thead>
  ),
  tbody: ({ children }) => (
    <tbody className="divide-y divide-border">{children}</tbody>
  ),
  tr: ({ children }) => <tr className="align-top">{children}</tr>,
  th: ({ children, style }) => (
    <th style={style} scope="col" className="px-3 py-2.5 font-semibold text-navy">
      {children}
    </th>
  ),
  td: ({ children, style }) => (
    <td style={style} className="px-3 py-2.5 text-foreground">
      {children}
    </td>
  ),
  hr: () => <hr className="my-5 border-border" />,
  a: ({ href, children }) => {
    const safeHref = href ? sanitizeMarkdownUrl(href) : null;
    if (!safeHref) {
      return <>{children}</>;
    }
    const isExternal = /^https?:\/\//i.test(safeHref);
    return (
      <a
        href={safeHref}
        target={isExternal ? '_blank' : undefined}
        rel={isExternal ? 'noopener noreferrer' : undefined}
        className="break-words font-medium text-primary hover:text-bright"
      >
        {children}
      </a>
    );
  },
  img: ({ alt }) => <>{alt ?? ''}</>,
};

/**
 * Renders assistant Markdown responses using react-markdown + remark-gfm with strict URL allowlisting
 * and raw HTML evaluation disabled.
 */
export function MarkdownContent({ content }: { content: string }) {
  if (!content) {
    return null;
  }

  return (
    <Markdown
      remarkPlugins={[remarkGfm]}
      urlTransform={(url) => sanitizeMarkdownUrl(url) ?? ''}
      components={markdownComponents}
    >
      {content}
    </Markdown>
  );
}
