import { type FormEvent, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { ArrowLeft, Calendar, CheckCircle2, Info, Stethoscope } from 'lucide-react';
import { Link, useRoute } from 'wouter';
import { PageHeader } from '@/components/page-header';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { Skeleton } from '@/components/ui/skeleton';
import { createAppointmentRequest, getDoctorProfile } from '@/lib/api';
import { SPECIALIST_BY_CATEGORY } from '@/lib/specialists';
import { useTheme } from '@/lib/theme';

export default function DoctorProfilePage() {
  const { isDarkMode, toggleTheme } = useTheme();
  const [, params] = useRoute('/doctors/:id');
  const doctorId = params?.id ?? '';

  const [preferredDate, setPreferredDate] = useState('');
  const [note, setNote] = useState('');
  const [accessToken, setAccessToken] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState('');
  const [submitSuccess, setSubmitSuccess] = useState('');

  const { data: doctor, isPending, error } = useQuery({
    queryKey: ['doctor-profile', doctorId],
    queryFn: () => getDoctorProfile(doctorId),
    enabled: Boolean(doctorId),
  });

  const handleRequest = async (e: FormEvent) => {
    e.preventDefault();
    if (!doctor) return;
    setSubmitError('');
    setSubmitSuccess('');
    if (!accessToken.trim()) {
      setSubmitError(
        'An authenticated patient Bearer token is required to submit a request. Roles are verified strictly on the server.',
      );
      return;
    }
    setSubmitting(true);
    try {
      const created = await createAppointmentRequest(
        {
          doctor_id: doctor.id,
          topic_category: doctor.categories[0] || 'general-metabolic',
          preferred_date: preferredDate || 'Next available (demo)',
          note,
        },
        accessToken.trim(),
      );
      setSubmitSuccess(`Request submitted (status: ${created.status}). View status on the dashboard.`);
      setNote('');
    } catch (err) {
      setSubmitError(err instanceof Error ? err.message : 'Unable to submit request.');
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="flex min-h-screen flex-col bg-background text-foreground">
      <PageHeader showSession={false} isDarkMode={isDarkMode} onToggleTheme={toggleTheme} />

      <main className="mx-auto w-full max-w-4xl flex-1 space-y-6 px-4 py-8 sm:px-8 sm:py-10">
        <Button asChild variant="ghost" size="sm">
          <Link href="/doctors">
            <ArrowLeft size={14} aria-hidden="true" />
            Back to directory
          </Link>
        </Button>

        {isPending ? (
          <Skeleton className="h-64 rounded-[16px]" />
        ) : error || !doctor ? (
          <Card className="p-6 text-sm text-muted-foreground">
            {error instanceof Error ? error.message : 'Demo profile not found.'}
          </Card>
        ) : (
          <div className="space-y-6">
            <Card>
              <CardHeader>
                <div className="mb-2 flex flex-wrap items-center gap-2">
                  <Badge variant="warning">Demo data</Badge>
                  <Badge variant="teal">{doctor.specialty}</Badge>
                </div>
                <CardTitle className="flex items-center gap-2 text-2xl text-navy">
                  <Stethoscope size={22} className="text-teal" aria-hidden="true" />
                  {doctor.display_name}
                </CardTitle>
                <CardDescription>{doctor.availability}</CardDescription>
              </CardHeader>
              <CardContent className="space-y-4">
                <p className="text-sm leading-6 text-foreground">{doctor.bio}</p>
                <div className="flex flex-wrap gap-2">
                  {doctor.categories.map((catId) => (
                    <Badge key={catId} variant="secondary">
                      {SPECIALIST_BY_CATEGORY[catId]?.category || catId}
                    </Badge>
                  ))}
                  {doctor.languages.map((lang) => (
                    <Badge key={lang} variant="outline">
                      {lang}
                    </Badge>
                  ))}
                </div>
                <div className="flex items-start gap-2 rounded-[12px] border border-amber-300 bg-amber-50/50 p-3 text-xs leading-5 text-amber-950 dark:border-amber-500/45 dark:bg-amber-950/25 dark:text-amber-100">
                  <Info size={15} className="mt-0.5 shrink-0" aria-hidden="true" />
                  <span>
                    Fictional demo profile only. No live chat, clinical consultations, or payments are supported.
                  </span>
                </div>
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <CardTitle className="flex items-center gap-2 text-lg text-navy">
                  <Calendar size={18} className="text-primary" aria-hidden="true" />
                  Request an appointment (demo)
                </CardTitle>
                <CardDescription>
                  Requires a server-verified patient account token. Status starts as <strong>pending</strong> until the assigned doctor accepts or declines.
                </CardDescription>
              </CardHeader>
              <CardContent>
                <form onSubmit={handleRequest} className="space-y-4">
                  <div className="space-y-1">
                    <label htmlFor="appt-token" className="text-xs font-medium text-muted-foreground">
                      Patient access token (Supabase Bearer JWT)
                    </label>
                    <input
                      id="appt-token"
                      type="password"
                      value={accessToken}
                      onChange={(e) => setAccessToken(e.target.value)}
                      placeholder="Paste authenticated patient Bearer token…"
                      className="min-h-10 w-full rounded-[12px] border border-border bg-background px-3 text-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-bright"
                    />
                  </div>
                  <div className="space-y-1">
                    <label htmlFor="appt-date" className="text-xs font-medium text-muted-foreground">
                      Preferred date
                    </label>
                    <input
                      id="appt-date"
                      type="date"
                      value={preferredDate}
                      onChange={(e) => setPreferredDate(e.target.value)}
                      className="min-h-10 w-full rounded-[12px] border border-border bg-background px-3 text-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-bright"
                    />
                  </div>
                  <div className="space-y-1">
                    <label htmlFor="appt-note" className="text-xs font-medium text-muted-foreground">
                      Brief note (optional)
                    </label>
                    <textarea
                      id="appt-note"
                      value={note}
                      onChange={(e) => setNote(e.target.value)}
                      rows={3}
                      placeholder="Topics you want to discuss (do not enter emergency symptoms — call 112)."
                      className="w-full rounded-[12px] border border-border bg-background p-3 text-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-bright"
                    />
                  </div>

                  {submitError && (
                    <p className="rounded-[12px] border border-amber-300 bg-amber-50/50 p-3 text-xs text-amber-950 dark:border-amber-500/45 dark:bg-amber-950/25 dark:text-amber-100">
                      {submitError}
                    </p>
                  )}
                  {submitSuccess && (
                    <p className="flex items-center gap-2 rounded-[12px] border border-teal/40 bg-accent p-3 text-xs text-accent-foreground">
                      <CheckCircle2 size={14} aria-hidden="true" />
                      {submitSuccess}
                    </p>
                  )}

                  <Button type="submit" disabled={submitting}>
                    {submitting ? 'Submitting…' : 'Send appointment request'}
                  </Button>
                </form>
              </CardContent>
            </Card>
          </div>
        )}
      </main>
    </div>
  );
}
