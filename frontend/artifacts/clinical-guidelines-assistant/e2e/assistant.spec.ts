import { expect, test } from '@playwright/test';

const HEALTH_HYBRID = {
  status: 'ok',
  retrieval_mode: 'hybrid',
  supported_topics: ['Asthma', 'COPD', 'Chronic Kidney Disease', 'Diabetes', 'Hypertension', 'Dengue', 'Tuberculosis'],
};

const CKD_RESPONSE = {
  answer: 'Chronic kidney disease is diagnosed with blood eGFR and urine albumin tests.\n\n**Medical information disclaimer:** General educational information only.',
  route: 'general-info',
  sources: [
    {
      title: 'Chronic Kidney Disease (CKD)',
      url: 'https://www.niddk.nih.gov/health-information/kidney-disease/chronic-kidney-disease-ckd',
      section_path: 'CKD > Overview',
      publisher: 'NIDDK (NIH)',
      excerpt: 'CKD means kidneys are damaged and cannot filter blood as well as they should.',
    },
  ],
};

test.beforeEach(async ({ page }) => {
  await page.route('**/health', (route) => route.fulfill({ json: HEALTH_HYBRID }));
});

test('empty state, ask a question, open a citation, and close with Escape', async ({ page }) => {
  await page.route('**/chat', (route) => route.fulfill({ json: CKD_RESPONSE }));

  await page.goto('/assistant');
  await expect(page.getByTestId('empty-state')).toBeVisible();

  const input = page.getByTestId('input-question');
  await input.fill('How is chronic kidney disease diagnosed?');
  await input.press('Enter');

  await expect(page.getByTestId('message-list')).toBeVisible();
  await expect(page.getByText('Chronic kidney disease is diagnosed with blood eGFR')).toBeVisible();

  // Open citation card [1]
  const firstCitation = page.locator('[data-testid^="button-citation-"]').first();
  await firstCitation.click();

  const panel = page.locator('[data-testid="citation-detail-panel"], [data-testid="mobile-citation-panel"]');
  await expect(panel).toBeVisible();
  await expect(panel).toContainText('CKD means kidneys are damaged');
  await expect(panel.getByTestId('link-citation-original')).toHaveAttribute('href', /niddk\.nih\.gov/);

  // Keyboard Escape closes citation panel
  await page.keyboard.press('Escape');
  await expect(panel).toBeHidden();
});

test('emergency alert shows 112 and renders no citations', async ({ page }) => {
  await page.route('**/chat', (route) =>
    route.fulfill({
      json: {
        answer: 'This may be a medical emergency. Call **112** immediately.',
        route: 'emergency',
        sources: [],
      },
    }),
  );

  await page.goto('/assistant');
  await page.getByTestId('input-question').fill('I have severe chest pain right now');
  await page.getByTestId('button-send').click();

  await expect(page.getByText('Urgent-care alert')).toBeVisible();
  await expect(page.getByText(/112/)).toBeVisible();
  await expect(page.locator('[data-testid^="sources-card-"]')).toHaveCount(0);
});

test('new conversation resets chat back to empty state', async ({ page, isMobile }) => {
  await page.route('**/chat', (route) => route.fulfill({ json: CKD_RESPONSE }));

  await page.goto('/assistant');
  await page.getByTestId('input-question').fill('How is chronic kidney disease diagnosed?');
  await page.getByTestId('button-send').click();
  await expect(page.getByTestId('message-list')).toBeVisible();

  if (isMobile) {
    await page.getByTestId('button-open-drawer').click();
    await expect(page.getByTestId('mobile-sidebar-drawer')).toBeVisible();
    await page.getByTestId('button-sidebar-new-conversation').click();
  } else {
    await page.getByTestId('button-sidebar-new-conversation').click();
  }

  await expect(page.getByTestId('empty-state')).toBeVisible();
});

test('slow network shows loading skeleton and backend down offers retry', async ({ page }) => {
  let attempt = 0;
  await page.route('**/chat', async (route) => {
    attempt += 1;
    if (attempt === 1) {
      await new Promise((r) => setTimeout(r, 800));
      await route.abort('failed');
      return;
    }
    await route.fulfill({ json: CKD_RESPONSE });
  });

  await page.goto('/assistant');
  await page.getByTestId('input-question').fill('How is chronic kidney disease diagnosed?');
  await page.getByTestId('button-send').click();

  await expect(page.getByTestId('status-loading')).toBeVisible();
  await expect(page.locator('[data-testid^="message-error-"]')).toBeVisible();

  await page.locator('[data-testid^="button-retry-"]').click();
  await expect(page.getByText('Chronic kidney disease is diagnosed with blood eGFR')).toBeVisible();
});
