import { defineStore } from 'pinia'
import {
  api,
  clearEventPayloadCache,
  isAbortError,
  type ActiveModelSummary,
  type Attachment,
  type BootstrapInfo,
  type Conversation,
  type ConversationDetail,
  type ConversationEvents,
  type Message,
  type RunEvent,
} from '../api'

const TIMELINE_PAGE = 30
const MAX_DETAIL_CACHE = 16
const DRAFT_PREFIX = 'shuiyuan.draft.'
let selectionVersion = 0
let loadVersion = 0

export interface WebRunState {
  running: boolean
  liveEvents: RunEvent[]
  error: string
  lastFailedMessage: string
  lastFailedFiles: File[]
}

function emptyRunState(): WebRunState {
  return { running: false, liveEvents: [], error: '', lastFailedMessage: '', lastFailedFiles: [] }
}

interface ChannelCacheEntry {
  conversations: Conversation[]
  hasMore: boolean
  selectedId: string | null
  search: string
}

interface StoreCaches {
  details: Map<string, ConversationDetail>
  channels: Partial<Record<'web' | 'forum', ChannelCacheEntry>>
  selectController: AbortController | null
  loadController: AbortController | null
  streamControllers: Map<string, AbortController>
  userStopped: Set<string>
}

const storeCaches = new WeakMap<object, StoreCaches>()

function cachesFor(store: object): StoreCaches {
  let caches = storeCaches.get(store)
  if (!caches) {
    caches = {
      details: new Map(),
      channels: {},
      selectController: null,
      loadController: null,
      streamControllers: new Map(),
      userStopped: new Set(),
    }
    storeCaches.set(store, caches)
  }
  return caches
}

function getCachedDetail(caches: StoreCaches, id: string): ConversationDetail | undefined {
  const entry = caches.details.get(id)
  if (!entry) return undefined
  caches.details.delete(id)
  caches.details.set(id, entry)
  return entry
}

function setCachedDetail(caches: StoreCaches, detail: ConversationDetail): void {
  const id = detail.conversation.id
  caches.details.delete(id)
  if (caches.details.size >= MAX_DETAIL_CACHE) {
    const oldest = caches.details.keys().next().value
    if (oldest !== undefined) caches.details.delete(oldest)
  }
  caches.details.set(id, detail)
}

function mergeById<T extends { id: string | number }>(fresh: T[], existing: T[]): T[] {
  const seen = new Set(fresh.map(item => item.id))
  return [...fresh, ...existing.filter(item => !seen.has(item.id))]
}

function mergeMessagesChronological(olderPool: Message[], fresh: Message[], failedInputs: Message[] = []): Message[] {
  const freshIds = new Set(fresh.map(item => item.id))
  const keptOlder = olderPool.filter(item => !freshIds.has(item.id))
  return [...keptOlder, ...fresh, ...failedInputs].sort((a, b) => {
    if (a.created_at === b.created_at) return 0
    return a.created_at < b.created_at ? -1 : 1
  })
}

function mergeDetailSnapshot(
  fresh: ConversationDetail,
  previous: ConversationDetail,
  channel: 'web' | 'forum',
  preserveFailedLocal: boolean,
): ConversationDetail {
  const failedInputs = preserveFailedLocal && channel === 'web'
    ? previous.messages.filter(item => item.id.startsWith('local:') && (item.status === 'failed' || item.status === 'stopped'))
    : []
  if (preserveFailedLocal) {
    const keptIds = new Set(failedInputs.map(item => item.id))
    revokeLocalPreviews(previous.messages.filter(item => !keptIds.has(item.id)))
  }
  const olderPool = previous.messages.filter(item => !item.id.startsWith('local:'))
  const freshIds = new Set(fresh.messages.map(item => item.id))
  const hasOlderLoaded = olderPool.some(item => !freshIds.has(item.id))
  return {
    ...fresh,
    messages: mergeMessagesChronological(olderPool, fresh.messages, failedInputs),
    runs: mergeById(fresh.runs || [], previous.runs || []),
    events: mergeById(fresh.events, previous.events).sort((a, b) => a.id - b.id),
    has_more: hasOlderLoaded ? previous.has_more : fresh.has_more,
    next_cursor: hasOlderLoaded ? previous.next_cursor : fresh.next_cursor,
    events_has_more: Boolean(previous.events_has_more || fresh.events_has_more),
  }
}

function revokeLocalPreviews(messages: Message[] | undefined) {
  for (const message of messages || []) {
    for (const attachment of message.attachments) {
      if (attachment.artifact_id.startsWith('local:') && attachment.url.startsWith('blob:')) {
        URL.revokeObjectURL(attachment.url)
      }
    }
  }
}

export const useConversations = defineStore('conversations', {
  state: () => ({
    channel: (typeof sessionStorage !== 'undefined' && sessionStorage.getItem('shuiyuan.monitor.channel') === 'forum' ? 'forum' : 'web') as 'web' | 'forum',
    conversations: [] as Conversation[],
    selected: null as ConversationDetail | null,
    loading: false,
    loadError: '',
    search: '',
    hasMore: false,
    loadingOlder: false,
    selectingId: null as string | null,
    runsByConversation: {} as Record<string, WebRunState>,
    activeModels: {
      web: { id: 'default', name: '默认（官方 DeepSeek）', model: 'deepseek-flash' },
      forum: { id: 'default', name: '默认（官方 DeepSeek）', model: 'deepseek-flash' },
    } as Record<'web' | 'forum', ActiveModelSummary>,
  }),
  getters: {
    activeRunState(state): WebRunState | undefined {
      const id = state.selected?.conversation.id
      return id ? state.runsByConversation[id] : undefined
    },
    running(): boolean {
      return Boolean(this.activeRunState?.running)
    },
    liveEvents(): RunEvent[] {
      return this.activeRunState?.liveEvents || []
    },
    error(state): string {
      const id = state.selected?.conversation.id
      return (id ? state.runsByConversation[id]?.error : '') || state.loadError
    },
    lastFailedMessage(): string {
      return this.activeRunState?.lastFailedMessage || ''
    },
    lastFailedFiles(): File[] {
      return this.activeRunState?.lastFailedFiles || []
    },
    isConversationRunning: state => (id: string): boolean => Boolean(state.runsByConversation[id]?.running),
  },
  actions: {
    getDraft(conversationId: string): string {
      try {
        return typeof sessionStorage !== 'undefined' ? (sessionStorage.getItem(`${DRAFT_PREFIX}${conversationId}`) || '') : ''
      } catch {
        return ''
      }
    },
    setDraft(conversationId: string, text: string): void {
      try {
        if (typeof sessionStorage === 'undefined') return
        if (text) sessionStorage.setItem(`${DRAFT_PREFIX}${conversationId}`, text)
        else sessionStorage.removeItem?.(`${DRAFT_PREFIX}${conversationId}`)
      } catch {
        /* ignore storage quota errors */
      }
    },
    clearDraft(conversationId: string): void {
      try {
        if (typeof sessionStorage !== 'undefined') sessionStorage.removeItem?.(`${DRAFT_PREFIX}${conversationId}`)
      } catch {
        /* ignore */
      }
    },
    async loadBootstrap() {
      try {
        const info = await api<BootstrapInfo>('/api/bootstrap')
        if (info.active_models) this.activeModels = info.active_models
      } catch {
        /* keep fallback labels */
      }
    },
    async load(more = false) {
      const caches = cachesFor(this)
      if (!more) {
        caches.loadController?.abort()
        caches.loadController = new AbortController()
      }
      const signal = !more ? caches.loadController?.signal : undefined
      const version = ++loadVersion
      const channel = this.channel
      this.loading = true; this.loadError = ''
      try {
        const offset = more ? this.conversations.length : 0
        const page = await api<Conversation[]>(
          `/api/conversations?channel=${this.channel}&search=${encodeURIComponent(this.search)}&limit=50&offset=${offset}`,
          signal ? { signal } : {},
        )
        if (version !== loadVersion || channel !== this.channel) return
        this.conversations = more ? [...this.conversations, ...page] : page
        this.hasMore = page.length === 50
        caches.channels[channel] = {
          conversations: this.conversations,
          hasMore: this.hasMore,
          selectedId: this.selected?.conversation.id || caches.channels[channel]?.selectedId || null,
          search: this.search,
        }
      }
      catch (error) {
        if (isAbortError(error)) return
        if (version === loadVersion && channel === this.channel) this.loadError = String(error)
      }
      finally { if (version === loadVersion) this.loading = false }
    },
    // Live monitor refresh: merge the newest page into the loaded list instead of
    // replacing it, so "加载更多" pages and the open topic survive.
    async refresh() {
      const caches = cachesFor(this)
      const version = ++loadVersion
      const channel = this.channel
      try {
        const page = await api<Conversation[]>(`/api/conversations?channel=${this.channel}&search=${encodeURIComponent(this.search)}&limit=50&offset=0`)
        if (version !== loadVersion || channel !== this.channel) return
        const incoming = new Map(page.map(item => [item.id, item]))
        const merged = this.conversations.map(item => incoming.get(item.id) || item)
        for (const item of page) {
          if (!this.conversations.some(existing => existing.id === item.id)) merged.unshift(item)
        }
        this.conversations = merged
        if (page.length === 50) this.hasMore = true
        caches.channels[channel] = {
          conversations: this.conversations,
          hasMore: this.hasMore,
          selectedId: this.selected?.conversation.id || caches.channels[channel]?.selectedId || null,
          search: this.search,
        }
      }
      catch (error) {
        if (isAbortError(error)) return
        if (version === loadVersion && channel === this.channel) this.loadError = String(error)
      }
    },
    async select(id: string, background = false, options: { force?: boolean } = {}) {
      const caches = cachesFor(this)
      const channel = this.channel
      if (!background) {
        caches.selectController?.abort()
        caches.selectController = null
        this.loadError = ''
      }
      const cached = !background && !options.force ? getCachedDetail(caches, id) : undefined
      if (cached) {
        if (this.selected?.conversation.id !== id) revokeLocalPreviews(this.selected?.messages)
        this.selected = cached
        this.selectingId = null
        sessionStorage.setItem('shuiyuan.monitor.selected', id)
        caches.channels[channel] = {
          conversations: this.conversations,
          hasMore: this.hasMore,
          selectedId: id,
          search: this.search,
        }
        const swrVersion = ++selectionVersion
        const swrController = new AbortController()
        caches.selectController = swrController
        try {
          const detail = await api<ConversationDetail>(
            `/api/conversations/${id}?limit=${TIMELINE_PAGE}&compact_events=1`,
            { signal: swrController.signal },
          )
          if (swrVersion !== selectionVersion || channel !== this.channel || this.selected?.conversation.id !== id) return
          const merged = mergeDetailSnapshot(detail, this.selected, channel, true)
          this.selected = merged
          setCachedDetail(caches, merged)
        } catch (error) {
          if (!isAbortError(error) && swrVersion === selectionVersion) this.loadError = String(error)
        }
        return
      }

      const version = background ? selectionVersion : ++selectionVersion
      const controller = !background ? new AbortController() : null
      if (controller) caches.selectController = controller
      // Foreground selection highlights the sidebar entry only when the conversation
      // is not already on screen.
      if (!background) {
        this.selectingId = this.selected?.conversation.id === id ? null : id
        this.loadError = ''
      }
      try {
        const detail = await api<ConversationDetail>(
          `/api/conversations/${id}?limit=${TIMELINE_PAGE}&compact_events=1`,
          controller ? { signal: controller.signal } : {},
        )
        if (version !== selectionVersion || channel !== this.channel || (background && this.selected?.conversation.id !== id)) return
        const previous = this.selected
        if (background && previous && channel === 'forum') {
          const merged = mergeDetailSnapshot(detail, previous, channel, false)
          this.selected = merged
          setCachedDetail(caches, merged)
          return
        }
        if (background && previous && channel === 'web') {
          const merged = mergeDetailSnapshot(detail, previous, channel, true)
          this.selected = merged
          setCachedDetail(caches, merged)
          return
        }
        if (previous?.conversation.id !== id) revokeLocalPreviews(previous?.messages)
        this.selected = detail
        setCachedDetail(caches, detail)
        if (!background) {
          sessionStorage.setItem('shuiyuan.monitor.selected', id)
          caches.channels[channel] = {
            conversations: this.conversations,
            hasMore: this.hasMore,
            selectedId: id,
            search: this.search,
          }
        }
      } catch (error) {
        if (isAbortError(error)) return
        if (version === selectionVersion) this.loadError = String(error)
      } finally {
        if (!background && this.selectingId === id) this.selectingId = null
      }
    },
    async switchChannel(channel: 'web' | 'forum', targetId?: string) {
      const caches = cachesFor(this)
      const previousChannel = this.channel
      caches.channels[previousChannel] = {
        conversations: this.conversations,
        hasMore: this.hasMore,
        selectedId: this.selected?.conversation.id || caches.channels[previousChannel]?.selectedId || null,
        search: this.search,
      }
      caches.selectController?.abort()
      caches.selectController = null
      caches.loadController?.abort()
      caches.loadController = null
      this.channel = channel
      this.loadError = ''
      this.selectingId = null
      const cachedChannel = caches.channels[channel]
      if (cachedChannel) {
        this.search = cachedChannel.search
        this.conversations = cachedChannel.conversations
        this.hasMore = cachedChannel.hasMore
        const desiredId = targetId || cachedChannel.selectedId
        const cachedSelected = desiredId ? getCachedDetail(caches, desiredId) : undefined
        if (cachedSelected) {
          this.selected = cachedSelected
          await Promise.all([
            this.refresh(),
            this.select(cachedSelected.conversation.id, true),
          ])
          return
        }
        this.selected = null
        await this.load()
        if (this.channel === channel && this.conversations.length) {
          const resolvedId = desiredId && this.conversations.some(item => item.id === desiredId)
            ? desiredId
            : (targetId || this.conversations[0].id)
          await this.select(resolvedId)
        }
        return
      }
      this.search = ''
      this.conversations = []
      this.selected = null
      await this.load()
      if (this.channel === channel && (targetId || this.conversations.length)) {
        await this.select(targetId || this.conversations[0].id)
      }
    },
    // Prepends older entries; the caller restores the scroll position afterwards.
    async loadOlder() {
      const current = this.selected
      if (!current || !current.has_more || this.loadingOlder || !current.next_cursor) return
      this.loadingOlder = true
      try {
        const page = await api<ConversationDetail>(
          `/api/conversations/${current.conversation.id}?limit=${TIMELINE_PAGE}&before=${encodeURIComponent(current.next_cursor)}&compact_events=1`,
        )
        const loaded = this.selected
        if (!loaded || loaded.conversation.id !== current.conversation.id) return
        const updated: ConversationDetail = {
          ...loaded,
          messages: mergeById(page.messages, loaded.messages),
          runs: mergeById(page.runs || [], loaded.runs || []),
          events: mergeById(page.events, loaded.events).sort((a, b) => a.id - b.id),
          has_more: Boolean(page.has_more),
          next_cursor: page.next_cursor ?? null,
          events_has_more: Boolean(loaded.events_has_more || page.events_has_more),
        }
        this.selected = updated
        setCachedDetail(cachesFor(this), updated)
      } catch (error) {
        if (!isAbortError(error)) this.loadError = String(error)
      }
      finally { this.loadingOlder = false }
    },
    async loadOlderEvents() {
      const current = this.selected
      if (!current || !current.events_has_more) return
      const oldest = current.events[0]?.id
      const page = await api<ConversationEvents>(
        `/api/conversations/${current.conversation.id}/events?limit=200&compact_events=1${oldest ? `&before=${oldest}` : ''}`,
      )
      const loaded = this.selected
      if (!loaded || loaded.conversation.id !== current.conversation.id) return
      const updated: ConversationDetail = {
        ...loaded,
        events: mergeById(page.events, loaded.events).sort((a, b) => a.id - b.id),
        events_has_more: Boolean(page.has_more),
      }
      this.selected = updated
      setCachedDetail(cachesFor(this), updated)
    },
    async create() {
      const item = await api<Conversation>('/api/conversations', { method: 'POST', body: '{}' })
      await this.load(); await this.select(item.id)
      return item
    },
    async renameById(id: string, title: string) {
      await api(`/api/conversations/${id}`, { method: 'PATCH', body: JSON.stringify({ title }) })
      cachesFor(this).details.delete(id)
      if (this.selected?.conversation.id === id) await this.select(id, false, { force: true })
      await this.load()
    },
    async rename(title: string) {
      if (!this.selected) return
      await this.renameById(this.selected.conversation.id, title)
    },
    async clear() {
      if (!this.selected) return
      const id = this.selected.conversation.id
      await api(`/api/conversations/${id}/clear`, { method: 'POST' })
      cachesFor(this).details.delete(id)
      await this.select(id, false, { force: true })
    },
    async removeById(id: string) {
      const caches = cachesFor(this)
      caches.userStopped.add(id)
      caches.streamControllers.get(id)?.abort()
      await api(`/api/conversations/${id}`, { method: 'DELETE' })
      caches.details.delete(id)
      delete this.runsByConversation[id]
      this.clearDraft(id)
      clearEventPayloadCache(id)
      if (this.selected?.conversation.id === id) this.selected = null
      await this.load()
    },
    async remove() {
      if (!this.selected) return
      await this.removeById(this.selected.conversation.id)
    },
    stop(conversationId?: string) {
      const id = conversationId || this.selected?.conversation.id
      if (!id) return
      const caches = cachesFor(this)
      caches.userStopped.add(id)
      caches.streamControllers.get(id)?.abort()
    },
    async send(message: string, files: File[] = []) {
      if (!this.selected || this.selected.conversation.channel !== 'web') return
      if (!message.trim() && !files.length) return
      const conversationId = this.selected.conversation.id
      if (this.runsByConversation[conversationId]?.running) return

      const previousFailed = this.selected.messages.findIndex(item =>
        item.id.startsWith('local:') && (item.status === 'failed' || item.status === 'stopped') && item.content === message,
      )
      if (previousFailed >= 0) {
        const [failed] = this.selected.messages.splice(previousFailed, 1)
        revokeLocalPreviews(failed ? [failed] : [])
      }
      const pendingUrls: string[] = []
      const pendingAttachments: Attachment[] = files.map((file, index) => {
        const url = URL.createObjectURL(file); pendingUrls.push(url)
        return {
          artifact_id: `local:${Date.now()}:${index}`, url, mime_type: file.type,
          filename: file.name, source_kind: 'user_upload',
        }
      })
      const pendingMessage: Message = {
        id: `local:${Date.now()}`,
        role: 'user',
        content: message,
        status: 'sending',
        attachments: pendingAttachments,
        created_at: new Date().toISOString(),
        epoch: this.selected.conversation.context_epoch || 0,
      }
      this.selected.messages.push(pendingMessage)

      const caches = cachesFor(this)
      caches.userStopped.delete(conversationId)
      const controller = new AbortController()
      caches.streamControllers.set(conversationId, controller)
      this.runsByConversation[conversationId] = {
        ...(this.runsByConversation[conversationId] || emptyRunState()),
        running: true,
        error: '',
        liveEvents: [],
      }
      const runState = this.runsByConversation[conversationId]
      this.loadError = ''
      this.clearDraft(conversationId)

      try {
        let body: BodyInit
        let headers: HeadersInit | undefined
        if (files.length) {
          const form = new FormData(); form.set('message', message)
          for (const file of files) form.append('images', file, file.name)
          body = form
        } else {
          body = JSON.stringify({ message }); headers = { 'Content-Type': 'application/json' }
        }
        const response = await fetch(`/api/conversations/${conversationId}/messages/stream`, {
          method: 'POST', credentials: 'same-origin', headers, body, signal: controller.signal,
        })
        if (!response.ok || !response.body) throw new Error(await response.text())
        const reader = response.body.getReader(); const decoder = new TextDecoder(); let buffer = ''
        while (true) {
          const { value, done } = await reader.read(); if (done) break
          buffer += decoder.decode(value, { stream: true })
          const blocks = buffer.split('\n\n'); buffer = blocks.pop() || ''
          for (const block of blocks) {
            const event = block.match(/^event: (.+)$/m)?.[1] || 'message'
            const raw = block.match(/^data: (.+)$/m)?.[1]
            if (raw) {
              const payload = JSON.parse(raw)
              const { event_id, run_id, created_at, ...eventPayload } = payload
              runState.liveEvents.push({
                id: Number(event_id || runState.liveEvents.length + 1),
                run_id: String(run_id || ''),
                type: event,
                payload: eventPayload,
                created_at: String(created_at || new Date().toISOString()),
              })
              if (event === 'stream.error') throw new Error(payload.error || '请求失败')
            }
          }
        }
        runState.lastFailedMessage = ''
        runState.lastFailedFiles = []
        runState.error = ''
        runState.liveEvents = []
        pendingUrls.forEach(url => URL.revokeObjectURL(url))
        caches.details.delete(conversationId)
        if (this.selected?.conversation.id === conversationId) await this.select(conversationId, false, { force: true })
        if (this.channel === 'web') await this.load()
      } catch (error) {
        const stopped = caches.userStopped.has(conversationId) && isAbortError(error)
        caches.userStopped.delete(conversationId)
        if (stopped) {
          pendingMessage.status = 'stopped'
          runState.lastFailedMessage = message
          runState.lastFailedFiles = files
          runState.error = ''
          if (this.selected?.conversation.id === conversationId) await this.select(conversationId, true)
          return
        }
        pendingMessage.status = 'failed'
        runState.lastFailedMessage = message
        runState.lastFailedFiles = files
        if (this.selected?.conversation.id === conversationId) await this.select(conversationId, true)
        runState.error = String(error)
      } finally {
        if (caches.streamControllers.get(conversationId) === controller) {
          caches.streamControllers.delete(conversationId)
        }
        runState.running = false
      }
    },
  },
})
