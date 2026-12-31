import { type FormEvent, useState } from 'react';
import { Calendar, Check, ShieldCheck, X } from 'lucide-react';
import { Link } from 'wouter';
import { PageHeader } from '@/components/page-header';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import {
  type AppointmentRecord,
  listAppointments,
  updateAppointmentStatus,
} from '@/lib/api';
import { useTheme } from '@/lib/theme';

function statusBadgeVariant(status: AppointmentRecord['status']) {
  if (status === 'accepted') return 'teal' as const;
  if (status === 'declined') return 'warning' as const;
  return 'default' as const;
}

export default function DashboardPage() {
  const { isDarkMode, toggleTheme } = useTheme();
  const [accessToken, setAccessToken] = useState('');
  const [role, setRole] = useState('');
  const [appointments, setAppointments] = useState<AppointmentRecord[]>([]);
  const [loading, setLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState('');

  const handleLoad = async (e?: FormEvent) => {
    e?.preventDefault();
    if (!accessToken.trim()) {
      setErrorMsg('Enter an authenticated Bearer token to load your role-scoped dashboard.');
      return;
    }
    setLoading(true);
    setErrorMsg('');
    try {
      const res = await listAppointments(accessToken.trim());
      setRole(res.role);
      setAppointments(res.appointments);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Unable to load dashboard.');
      setAppointments([]);
      setRole('');
    } finally {
      setLoading(false);
    }
  };

  const handleDecision = async (requestId: string, status: 'accepted' | 'declined') => {
    setErrorMsg('');
    try {
      const updated = await updateAppointmentStatus(requestId, status, accessToken.trim());
      setAppointments((prev) => prev.map((item) => (item.id === requestId ? updated : item)));
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Unable to update request status.');
    }
  };

  return (
    <div className="flex min-h-screen flex-col bg-background text-foreground">
      <PageHeader showSession={false} isDarkMode={isDarkMode} onToggleTheme={toggleTheme} />

      <main className="mx-auto w-full max-w-4xl flex-1 space-y-6 px-4 py-8 sm:px-8 sm:py-10">
        <div className="flex flex-wrap items-end justify-between gap-3">
          <div className="space-y-2">
            <div className="flex flex-wrap items-center gap-2">
              <Badge variant="warning">Demo data</Badge>
              {role && <Badge variant="navy">Server role: {role}</Badge>}
            </div>
            <h1 className="font-display text-2xl font-semibold tracking-tight text-navy sm:text-3xl">
              Appointments Dashboard
            </h1>
            <p className="max-w-2xl text-sm leading-6 text-muted-foreground">
              Patients see sent request statuses. Assigned doctors can accept or decline incoming requests. Admins oversee all requests. Roles are enforced strictly server-side.
            </p>
          </div>
          <Button asChild variant="outline" size="sm">
            <Link href="/doctors">Browse demo directory</Link>
          </Button>
        </div>

        <Card>
          <CardHeader className="pb-3">
            <CardTitle className="flex items-center gap-2 text-base text-navy">
              <ShieldCheck size={17} className="text-teal" aria-hidden="true" />
              Authenticate to view role-scoped requests
            </CardTitle>
            <CardDescription>
              No self-selected roles: the backend derives <code>patient</code>, <code>doctor</code>, or <code>admin</code> from your verified token and database profile.
            </CardDescription>
          </CardHeader>
          <CardContent>
            <form onSubmit={handleLoad} className="flex flex-col gap-2 sm:flex-row">
              <label htmlFor="dash-token" className="sr-only">
                Bearer access token
              </label>
              <input
                id="dash-token"
                type="password"
                value={accessToken}
                onChange={(e) => setAccessToken(e.target.value)}
                placeholder="Paste verified Supabase Bearer token…"
                className="min-h-10 flex-1 rounded-[12px] border border-border bg-background px-3 text-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-bright"
              />
              <Button type="submit" disabled={loading}>
                {loading ? 'Loading…' : 'Load dashboard'}
              </Button>
            </form>
          </CardContent>
        </Card>

        {errorMsg && (
          <Card className="border-amber-300 bg-amber-50/50 p-4 text-sm text-amber-950 dark:border-amber-500/45 dark:bg-amber-950/25 dark:text-amber-100">
            {errorMsg}
          </Card>
        )}

        {role && (
          <Card>
            <CardHeader>
              <CardTitle className="flex items-center gap-2 text-lg text-navy">
                <Calendar size={18} className="text-primary" aria-hidden="true" />
                Appointment requests ({appointments.length})
              </CardTitle>
            </CardHeader>
            <CardContent className="space-y-3">
              {appointments.length === 0 ? (
                <p className="text-sm text-muted-foreground">No appointment requests found for this account.</p>
              ) : (
                appointments.map((appt) => (
                  <div
                    key={appt.id}
                    className="flex flex-col gap-3 rounded-[12px] border border-border bg-background/70 p-4 sm:flex-row sm:items-center sm:justify-between"
                  >
                    <div className="space-y-1">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="text-sm font-semibold text-navy">
                          {appt.doctor_name || appt.doctor_id}
                        </span>
                        <Badge variant={statusBadgeVariant(appt.status)}>{appt.status}</Badge>
                      </div>
                      <p className="text-xs text-muted-foreground">
                        {appt.specialty} · Category: {appt.topic_category} · Preferred date: {appt.preferred_date}
                      </p>
                      {appt.note && <p className="text-xs leading-5 text-foreground">{appt.note}</p>}
                    </div>

                    {(role === 'doctor' || role === 'admin') && appt.status === 'pending' && (
                      <div className="flex shrink-0 gap-2">
                        <Button
                          type="button"
                          size="sm"
                          onClick={() => void handleDecision(appt.id, 'accepted')}
                        >
                          <Check size={14} aria-hidden="true" />
                          Accept
                        </Button>
                        <Button
                          type="button"
                          variant="outline"
                          size="sm"
                          onClick={() => void handleDecision(appt.id, 'declined')}
                        >
                          <X size={14} aria-hidden="true" />
                          Decline
                        </Button>
                      </div>
                    )}
                  </div>
                ))
              )}
            </CardContent>
          </Card>
        )}
      </main>
    </div>
  );
}
