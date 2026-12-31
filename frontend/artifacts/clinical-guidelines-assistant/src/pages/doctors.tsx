import { useMemo, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { ArrowRight, Calendar, Info, Search, Stethoscope } from 'lucide-react';
import { Link } from 'wouter';
import { PageHeader } from '@/components/page-header';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { Skeleton } from '@/components/ui/skeleton';
import { listDoctors } from '@/lib/api';
import { SPECIALIST_BY_CATEGORY, SPECIALIST_LIST } from '@/lib/specialists';
import { useTheme } from '@/lib/theme';

export default function Doctors() {
  const { isDarkMode, toggleTheme } = useTheme();
  const initialCategory = useMemo(() => {
    if (typeof window === 'undefined') return '';
    return new URLSearchParams(window.location.search).get('category') || '';
  }, []);

  const [categoryFilter, setCategoryFilter] = useState(initialCategory);
  const [specialtyFilter, setSpecialtyFilter] = useState('');
  const [searchQuery, setSearchQuery] = useState('');

  const { data, isPending, error } = useQuery({
    queryKey: ['doctors', specialtyFilter, categoryFilter, searchQuery],
    queryFn: () =>
      listDoctors({
        specialty: specialtyFilter || undefined,
        category: categoryFilter || undefined,
        query: searchQuery.trim() || undefined,
      }),
  });

  const doctors = data?.doctors ?? [];

  return (
    <div className="flex min-h-screen flex-col bg-background text-foreground">
      <PageHeader showSession={false} isDarkMode={isDarkMode} onToggleTheme={toggleTheme} />

      <main className="mx-auto w-full max-w-6xl flex-1 space-y-6 px-4 py-8 sm:px-8 sm:py-10">
        <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
          <div className="space-y-2">
            <div className="flex flex-wrap items-center gap-2">
              <Badge variant="warning">Demo data</Badge>
              <Badge variant="teal">8 Specialist Categories</Badge>
            </div>
            <h1 className="font-display text-2xl font-semibold tracking-tight text-navy sm:text-3xl">
              Specialist Directory
            </h1>
            <p className="max-w-2xl text-sm leading-6 text-muted-foreground">
              Explore which medical specialist matches each topic category. All profiles below are obviously fictional sample entries for demonstration only.
            </p>
          </div>

          <Button asChild variant="outline" size="sm">
            <Link href="/dashboard">
              <Calendar size={15} aria-hidden="true" />
              Appointments dashboard
            </Link>
          </Button>
        </div>

        <div className="flex items-start gap-2.5 rounded-[12px] border border-amber-300 bg-amber-50/60 p-3.5 text-xs leading-5 text-amber-950 dark:border-amber-500/45 dark:bg-amber-950/25 dark:text-amber-100">
          <Info size={16} className="mt-0.5 shrink-0" aria-hidden="true" />
          <span>
            <strong>Demo data:</strong> Profiles, schedules, and availability are fictional placeholders illustrating role-based specialist navigation. No real doctors, live chat, or payments are connected.
          </span>
        </div>

        {/* Filters */}
        <Card>
          <CardContent className="grid grid-cols-1 gap-3 pt-5 sm:grid-cols-3">
            <div className="space-y-1">
              <label htmlFor="doc-search" className="text-xs font-medium text-muted-foreground">
                Search
              </label>
              <div className="relative">
                <Search
                  size={15}
                  className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2 text-muted-foreground"
                  aria-hidden="true"
                />
                <input
                  id="doc-search"
                  type="text"
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  placeholder="Search specialty or category…"
                  className="min-h-10 w-full rounded-[12px] border border-border bg-background pl-9 pr-3 text-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-bright"
                />
              </div>
            </div>

            <div className="space-y-1">
              <label htmlFor="doc-category" className="text-xs font-medium text-muted-foreground">
                Topic category
              </label>
              <select
                id="doc-category"
                value={categoryFilter}
                onChange={(e) => setCategoryFilter(e.target.value)}
                className="min-h-10 w-full rounded-[12px] border border-border bg-background px-3 text-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-bright"
              >
                <option value="">All categories</option>
                {SPECIALIST_LIST.map((item) => (
                  <option key={item.category_id} value={item.category_id}>
                    {item.category}
                  </option>
                ))}
              </select>
            </div>

            <div className="space-y-1">
              <label htmlFor="doc-specialty" className="text-xs font-medium text-muted-foreground">
                Specialist type
              </label>
              <select
                id="doc-specialty"
                value={specialtyFilter}
                onChange={(e) => setSpecialtyFilter(e.target.value)}
                className="min-h-10 w-full rounded-[12px] border border-border bg-background px-3 text-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-bright"
              >
                <option value="">All specialties</option>
                {SPECIALIST_LIST.map((item) => (
                  <option key={item.specialist} value={item.specialist}>
                    {item.specialist}
                  </option>
                ))}
              </select>
            </div>
          </CardContent>
        </Card>

        {error && (
          <Card className="border-amber-300 bg-amber-50/40 p-4 text-sm">
            {error instanceof Error ? error.message : 'Unable to load directory.'}
          </Card>
        )}

        {isPending ? (
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
            {[1, 2, 3].map((k) => (
              <Skeleton key={k} className="h-48 rounded-[16px]" />
            ))}
          </div>
        ) : doctors.length === 0 ? (
          <Card className="p-8 text-center text-sm text-muted-foreground">
            No demo profiles match your current filters.
          </Card>
        ) : (
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
            {doctors.map((doctor) => (
              <Card key={doctor.id} className="flex h-full flex-col">
                <CardHeader className="pb-3">
                  <div className="mb-2 flex items-center justify-between gap-2">
                    <Badge variant="warning">Demo data</Badge>
                    <Stethoscope size={16} className="text-teal" aria-hidden="true" />
                  </div>
                  <CardTitle className="text-base text-navy">{doctor.display_name}</CardTitle>
                  <CardDescription className="font-medium text-primary">
                    {doctor.specialty}
                  </CardDescription>
                </CardHeader>
                <CardContent className="flex flex-1 flex-col justify-between gap-4">
                  <div className="space-y-2">
                    <p className="text-xs leading-5 text-muted-foreground">{doctor.bio}</p>
                    <div className="flex flex-wrap gap-1.5">
                      {doctor.categories.map((catId) => (
                        <Badge key={catId} variant="secondary" className="text-[11px]">
                          {SPECIALIST_BY_CATEGORY[catId]?.category || catId}
                        </Badge>
                      ))}
                    </div>
                  </div>

                  <Button asChild variant="outline" size="sm" className="w-full justify-between">
                    <Link href={`/doctors/${doctor.id}`}>
                      View profile &amp; request
                      <ArrowRight size={14} aria-hidden="true" />
                    </Link>
                  </Button>
                </CardContent>
              </Card>
            ))}
          </div>
        )}
      </main>
    </div>
  );
}
