import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { MotionConfig } from 'framer-motion';
import { Route, Switch, useLocation, Router as WouterRouter } from 'wouter';
import { ErrorBoundary } from '@/components/error-boundary';
import { Toaster } from '@/components/ui/toaster';
import { TooltipProvider } from '@/components/ui/tooltip';
import DashboardPage from '@/pages/dashboard';
import DoctorProfilePage from '@/pages/doctor-profile';
import Doctors from '@/pages/doctors';
import Home from '@/pages/home';
import Landing from '@/pages/landing';
import NotFound from '@/pages/not-found';
import VisitPrep from '@/pages/visit-prep';

const queryClient = new QueryClient();

function Router() {
  return (
    <ErrorBoundary resetKey={useLocation()[0]}>
      <Switch>
        <Route path="/" component={Landing} />
        <Route path="/assistant" component={Home} />
        <Route path="/visit-prep" component={VisitPrep} />
        <Route path="/doctors" component={Doctors} />
        <Route path="/doctors/:id" component={DoctorProfilePage} />
        <Route path="/dashboard" component={DashboardPage} />
        <Route component={NotFound} />
      </Switch>
    </ErrorBoundary>
  );
}

function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <MotionConfig reducedMotion="user">
        <TooltipProvider>
          <WouterRouter base={import.meta.env.BASE_URL.replace(/\/$/, '')}>
            <Router />
          </WouterRouter>
          <Toaster />
        </TooltipProvider>
      </MotionConfig>
    </QueryClientProvider>
  );
}

export default App;
