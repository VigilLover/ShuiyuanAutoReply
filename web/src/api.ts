import type { ForumRun } from './forum'
export async function api<T>(path: string, init: RequestInit = {}): Promise<T> {
  const response = await fetch(path, {
    credentials: 'same-origin',
    headers: {
      'Content-Type': 'application/json',
      ...(init.headers || {}),
    },
    ...init,
  })
  if (!response.ok) {
    const body = await response.json().catch(() => ({ detail: response.statusText }))
    throw new Error(typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail))
  }
  return response.json()
}

export interface Conversation {
  id: string; channel: 'web' | 'forum' | 'api'; title: string; updated_at: string
  queued_count?: number; running_count?: number; external_id: string; bot_id: string; persona_id: string; title_custom: boolean; context_epoch?: number
}
export type AttachmentSource = 'user_upload' | 'forum_post' | 'forum_search' | 'web_search' | 'generated'
export interface Attachment {
  artifact_id: string; url: string; mime_type: string; filename?: string
  width?: number; height?: number; source_kind: AttachmentSource; source_url?: string
}
export interface Message {
  id: string; role: string; content: string; status: string; run_id?: string
  attachments: Attachment[]; created_at: string; epoch: number
}
export interface RunEvent { id: number; run_id: string; type: string; payload: Record<string, unknown>; created_at: string; payload_deferred?: boolean }
export interface ConversationDetail {
  runs?: ForumRun[]; conversation: Conversation; messages: Message[]; events: RunEvent[]
  has_more?: boolean; next_cursor?: string | null; events_has_more?: boolean
}
export interface ConversationEvents { events: RunEvent[]; has_more: boolean; next_cursor: number | null }
export interface ActiveModelSummary { id: string; name: string; model: string }
export interface BootstrapInfo {
  app: string
  channels: string[]
  web_enabled: boolean
  active_models?: Record<'web' | 'forum', ActiveModelSummary>
  runtime?: Record<string, number>
  reasoning?: Record<string, unknown>
}

const EVENT_PAYLOAD_CACHE_LIMIT = 200
const eventPayloadCache = new Map<string, Record<string, unknown>>()
const eventPayloadInflight = new Map<string, Promise<Record<string, unknown>>>()

export function isAbortError(error: unknown): boolean {
  return Boolean(error && typeof error === 'object' && 'name' in error && (error as { name?: unknown }).name === 'AbortError')
}

export async function loadEventPayload(conversationId: string, eventId: number): Promise<Record<string, unknown>> {
  const key = `${conversationId}:${eventId}`
  const cached = eventPayloadCache.get(key)
  if (cached) {
    eventPayloadCache.delete(key)
    eventPayloadCache.set(key, cached)
    return cached
  }
  const inflight = eventPayloadInflight.get(key)
  if (inflight) return inflight
  const request = api<RunEvent>(`/api/conversations/${conversationId}/events/${eventId}`)
    .then(event => {
      const payload = event.payload || {}
      if (eventPayloadCache.size >= EVENT_PAYLOAD_CACHE_LIMIT) {
        const oldest = eventPayloadCache.keys().next().value
        if (oldest !== undefined) eventPayloadCache.delete(oldest)
      }
      eventPayloadCache.set(key, payload)
      return payload
    })
    .finally(() => {
      eventPayloadInflight.delete(key)
    })
  eventPayloadInflight.set(key, request)
  return request
}

export function clearEventPayloadCache(conversationId?: string): void {
  if (!conversationId) {
    eventPayloadCache.clear()
    return
  }
  const prefix = `${conversationId}:`
  for (const key of Array.from(eventPayloadCache.keys())) {
    if (key.startsWith(prefix)) eventPayloadCache.delete(key)
  }
}
