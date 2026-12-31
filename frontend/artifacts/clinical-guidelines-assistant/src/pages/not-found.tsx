import { AlertCircle } from 'lucide-react';
import { Link } from 'wouter';
import { Button } from '@/components/ui/button';
import { Card, CardContent } from '@/components/ui/card';

export default function NotFound() {
  return (
    <div className="flex min-h-screen w-full items-center justify-center bg-background p-4 text-foreground">
      <Card className="w-full max-w-md">
        <CardContent className="pt-6">
          <div className="mb-4 flex items-center gap-3">
            <AlertCircle className="h-7 w-7 shrink-0 text-navy" aria-hidden="true" />
            <h1 className="font-display text-2xl font-semibold text-navy">
              404 Page Not Found
            </h1>
          </div>

          <p className="text-sm leading-6 text-muted-foreground">
            The requested page could not be found. Return to the Clinical Guidelines Assistant overview or open the assistant workspace.
          </p>

          <div className="mt-5 flex flex-col gap-2 sm:flex-row">
            <Button asChild className="w-full sm:w-auto">
              <Link href="/">Back to home</Link>
            </Button>
            <Button asChild variant="outline" className="w-full sm:w-auto">
              <Link href="/assistant">Open assistant</Link>
            </Button>
          </div>
        </CardContent>
      </Card>
    </div>
  );
}
