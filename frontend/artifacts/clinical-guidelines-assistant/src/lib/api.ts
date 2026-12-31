export type ChatRoute = 'general-info' | 'emergency' | 'out-of-scope';

export interface ChatSource {
  title: string;
  url: string;
  section_path?: string;
  publisher?: string;
  excerpt?: string;
}

export interface SendChatRequest {
  message: string;
  conversation_id: string;
}

export interface SendChatResponse {
  answer: string;
  route: ChatRoute;
  sources: ChatSource[];
}

export interface BackendHealth {
  status: string;
  retrieval_mode?: 'legacy' | 'hybrid';
  supported_topics?: string[];
}

export interface VisitPrepSection {
  key: string;
  title: string;
  has_evidence: boolean;
  message: string;
  items: string[];
  sources: ChatSource[];
}

export interface VisitPrepResponse {
  topic: string;
  disclaimer: string;
  sections: {
    questions_to_ask?: VisitPrepSection;
    things_to_note?: VisitPrepSection;
    warning_signs?: VisitPrepSection;
    [key: string]: VisitPrepSection | undefined;
  };
}

const DEFAULT_PROD_API_URL = 'https://clinical-guidelines-assistant.onrender.com';

function getApiBaseUrl(): string {
  const envUrl = import.meta.env.VITE_API_BASE_URL?.trim();
  if (envUrl && envUrl !== 'http://localhost:8000') {
    return envUrl.replace(/\/+$/, '');
  }

  // If running in browser and NOT on localhost / 127.0.0.1, fallback to production Render backend URL
  if (typeof window !== 'undefined') {
    const hostname = window.location.hostname;
    if (hostname !== 'localhost' && hostname !== '127.0.0.1') {
      return DEFAULT_PROD_API_URL;
    }
  }

  return (envUrl || 'http://localhost:8000').replace(/\/+$/, '');
}

function getApiUrl(): string {
  return `${getApiBaseUrl()}/chat`;
}

function isChatRoute(value: unknown): value is ChatRoute {
  return value === 'general-info' || value === 'emergency' || value === 'out-of-scope';
}

function parseChatResponse(value: unknown): SendChatResponse {
  if (!value || typeof value !== 'object') {
    throw new Error('The chat service returned an invalid response format.');
  }

  const candidate = value as Record<string, unknown>;
  if (typeof candidate.answer !== 'string' || !isChatRoute(candidate.route) || !Array.isArray(candidate.sources)) {
    throw new Error('The chat service returned an incomplete response.');
  }

  const sources = candidate.sources
    .filter(
      (source): source is Record<string, unknown> =>
        !!source &&
        typeof source === 'object' &&
        typeof (source as Record<string, unknown>).title === 'string' &&
        typeof (source as Record<string, unknown>).url === 'string',
    )
    .map((source): ChatSource => ({
      title: source.title as string,
      url: source.url as string,
      section_path: typeof source.section_path === 'string' ? source.section_path : '',
      publisher: typeof source.publisher === 'string' ? source.publisher : '',
      excerpt: typeof source.excerpt === 'string' ? source.excerpt : '',
    }));

  return { answer: candidate.answer, route: candidate.route, sources };
}

export async function sendChatMessage(payload: SendChatRequest): Promise<SendChatResponse> {
  const controller = new AbortController();
  // 75 second timeout to accommodate Render free-tier cold starts (~50s delay)
  const timeoutId = setTimeout(() => controller.abort(), 75000);

  try {
    const url = getApiUrl();
    const response = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
      signal: controller.signal,
    });

    clearTimeout(timeoutId);

    if (!response.ok) {
      if (response.status === 502 || response.status === 503 || response.status === 504) {
        throw new Error(
          `Backend service is currently starting up or temporarily unavailable (HTTP ${response.status}). Please wait a few moments and try again.`
        );
      }
      let errDetail = '';
      try {
        const errorJson = await response.json();
        if (errorJson && typeof errorJson.detail === 'string') {
          errDetail = `: ${errorJson.detail}`;
        }
      } catch {
        // ignore error parse failure
      }
      throw new Error(`Backend returned HTTP ${response.status}${errDetail}`);
    }

    let body: unknown;
    try {
      body = await response.json();
    } catch {
      throw new Error('The chat service returned unreadable JSON response.');
    }

    return parseChatResponse(body);
  } catch (error: any) {
    clearTimeout(timeoutId);
    if (error.name === 'AbortError') {
      throw new Error(
        'Backend request timed out. The server may be waking up from a cold start — please try sending your question again.'
      );
    }
    if (error instanceof TypeError && error.message.includes('fetch')) {
      throw new Error(
        `Could not connect to backend service at ${getApiBaseUrl()}. Please check your connection or CORS configuration.`
      );
    }
    throw error;
  }
}

/**
 * Queries `/health` with a short timeout to discover which retrieval mode and
 * topic list the active backend currently serves.
 */
export async function getHealthStatus(): Promise<BackendHealth | null> {
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), 5000);

  try {
    const response = await fetch(`${getApiBaseUrl()}/health`, {
      method: 'GET',
      signal: controller.signal,
    });
    clearTimeout(timeoutId);
    if (!response.ok) return null;

    const body = (await response.json()) as Record<string, unknown>;
    if (!body || typeof body !== 'object' || typeof body.status !== 'string') {
      return null;
    }

    const retrievalMode =
      body.retrieval_mode === 'legacy' || body.retrieval_mode === 'hybrid'
        ? body.retrieval_mode
        : undefined;
    const supportedTopics = Array.isArray(body.supported_topics)
      ? body.supported_topics.filter((topic): topic is string => typeof topic === 'string')
      : undefined;

    return {
      status: body.status,
      retrieval_mode: retrievalMode,
      supported_topics: supportedTopics,
    };
  } catch {
    clearTimeout(timeoutId);
    return null;
  }
}

/**
 * Generates a grounded doctor-visit preparation sheet for a supported topic
 * via `POST /visit-prep`. Private notes and checkboxes never leave the browser.
 */
export async function generateVisitPrepSheet(topic: string): Promise<VisitPrepResponse> {
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), 75000);

  try {
    const response = await fetch(`${getApiBaseUrl()}/visit-prep`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ topic }),
      signal: controller.signal,
    });
    clearTimeout(timeoutId);

    if (!response.ok) {
      let errDetail = '';
      try {
        const errorJson = (await response.json()) as Record<string, unknown>;
        if (errorJson && typeof errorJson.detail === 'string') {
          errDetail = `: ${errorJson.detail}`;
        }
      } catch {
        // ignore JSON parse failure
      }
      throw new Error(`Could not generate visit prep sheet (HTTP ${response.status})${errDetail}`);
    }

    const body = (await response.json()) as VisitPrepResponse;
    if (!body || typeof body.topic !== 'string' || !body.sections || typeof body.sections !== 'object') {
      throw new Error('The visit prep service returned an invalid response.');
    }
    return body;
  } catch (error: unknown) {
    clearTimeout(timeoutId);
    if (error instanceof Error && error.name === 'AbortError') {
      throw new Error('Request timed out while generating your visit prep sheet. Please try again.');
    }
    throw error;
  }
}
