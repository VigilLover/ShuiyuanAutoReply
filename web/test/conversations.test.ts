import assert from 'node:assert/strict'
import { registerHooks } from 'node:module'
import test from 'node:test'
import { createPinia, setActivePinia } from 'pinia'
import type { ConversationDetail } from '../src/api.ts'

// The app resolves extensionless imports through Vite; use the same TS source in Node.
registerHooks({
  resolve(specifier, context, nextResolve) {
    if (context.parentURL?.endsWith('/src/stores/conversations.ts') && specifier === '../api') {
      return nextResolve('../api.ts', context)
    }
    return nextResolve(specifier, context)
  },
})
const { useConversations } = await import('../src/stores/conversations.ts')

Object.defineProperty(globalThis, 'sessionStorage', { configurable: true, value: { getItem: () => null, setItem: () => {} } })

function detail(): ConversationDetail {
  return {
    conversation: { id: 'c', channel: 'web', title: 'test', updated_at: '', external_id: 'web', bot_id: 'bot', persona_id: 'bot', title_custom: false },
    messages: [], events: [],
  }
}

test('failed web request reloads persisted reasoning and keeps retry text, files and previews', async t => {
  setActivePinia(createPinia())
  const store = useConversations()
  store.selected = detail()
  const file = new File(['image'], 'fixture.png', { type: 'image/png' })
  const thought = 'full reasoning\n'.repeat(10000)
  const saved = detail()
  saved.messages = [{ id: 'failure', role: 'system', content: '请求失败', status: 'failed', run_id: 'r', created_at: '2099-01-01T00:00:00Z', epoch: 0, attachments: [] }]
  saved.events = [{ id: 1, run_id: 'r', type: 'model.reasoning', payload: { text: thought }, created_at: '' }, { id: 2, run_id: 'r', type: 'run.failed', payload: { error: 'empty answer' }, created_at: '' }]
  const revoked: string[] = []
  t.mock.method(URL, 'createObjectURL', () => 'blob:preview')
  t.mock.method(URL, 'revokeObjectURL', (url: string) => revoked.push(url))
  const fetch = t.mock.method(globalThis, 'fetch', async (path: string, init?: RequestInit) => {
    if (path.endsWith('/messages/stream')) {
      assert.ok(init?.body instanceof FormData)
      return new Response('event: stream.error\ndata: {"error":"empty answer"}\n\n')
    }
    assert.equal(path, '/api/conversations/c?limit=30&compact_events=1')
    return Response.json(saved)
  })
  await store.send('请总结', [file])
  assert.equal(fetch.mock.callCount(), 2)
  assert.equal(store.running, false)
  assert.match(store.error, /empty answer/)
  assert.equal(store.lastFailedMessage, '请总结')
  assert.equal(store.lastFailedFiles[0], file)
  assert.equal(store.selected?.events[0].payload.text, thought)
  const pending = store.selected?.messages.find(message => message.id.startsWith('local:'))
  assert.equal(pending?.status, 'failed')
  assert.equal(pending?.content, '请总结')
  assert.equal(pending?.attachments[0].url, 'blob:preview')
  assert.deepEqual(revoked, [])
  assert.equal(store.selected?.messages.at(-1)?.run_id, 'r')

  fetch.mock.mockImplementation(async (path: string) => {
    if (path.endsWith('/messages/stream')) return new Response('event: message.completed\ndata: {"text":"done"}\n\n')
    if (path === '/api/conversations/c?limit=30&compact_events=1') return Response.json(detail())
    return Response.json([])
  })
  await store.send(store.lastFailedMessage, store.lastFailedFiles)
  assert.ok(revoked.includes('blob:preview'))
  assert.equal(store.lastFailedMessage, '')
  assert.equal(store.lastFailedFiles.length, 0)
  assert.equal(store.liveEvents.length, 0)
})

test('a failed history refresh retains received reasoning and the original stream error', async t => {
  setActivePinia(createPinia())
  const store = useConversations()
  store.selected = detail()
  t.mock.method(globalThis, 'fetch', async (path: string) => {
    if (path.endsWith('/messages/stream')) return new Response('event: model.reasoning\ndata: {"text":"saved thought","run_id":"r","event_id":1}\n\nevent: stream.error\ndata: {"error":"empty answer"}\n\n')
    throw new Error('history unavailable')
  })
  await store.send('hello')
  assert.equal(store.running, false)
  assert.match(store.error, /empty answer/)
  assert.equal(store.liveEvents[0].payload.text, 'saved thought')
  assert.equal(store.selected?.messages[0].status, 'failed')
})

test('web conversations support LRU instant switch, SWR refresh, abort, and loadOlder', async t => {
  setActivePinia(createPinia())
  const store = useConversations()
  const aNewest: ConversationDetail = {
    conversation: { id: 'a', channel: 'web', title: 'A', updated_at: '2026-01-02T00:00:00Z', external_id: 'a', bot_id: 'bot', persona_id: 'bot', title_custom: false },
    messages: [{ id: 'm2', role: 'user', content: 'second', status: 'completed', attachments: [], created_at: '2026-01-02T00:00:00Z', epoch: 0 }],
    events: [],
    has_more: true,
    next_cursor: '2026-01-02T00:00:00Z|m2',
  }
  const aOlder: ConversationDetail = {
    ...aNewest,
    messages: [{ id: 'm1', role: 'user', content: 'first', status: 'completed', attachments: [], created_at: '2026-01-01T00:00:00Z', epoch: 0 }],
    has_more: false,
    next_cursor: null,
  }
  const bDetail: ConversationDetail = {
    conversation: { id: 'b', channel: 'web', title: 'B', updated_at: '2026-01-02T00:00:00Z', external_id: 'b', bot_id: 'bot', persona_id: 'bot', title_custom: false },
    messages: [{ id: 'b1', role: 'user', content: 'hello b', status: 'completed', attachments: [], created_at: '2026-01-02T00:00:00Z', epoch: 0 }],
    events: [],
    has_more: false,
    next_cursor: null,
  }
  let aborted = false
  let releasePending!: () => void
  const slowWait = new Promise<void>(resolve => { releasePending = resolve })

  t.mock.method(globalThis, 'fetch', async (path: string, init?: RequestInit) => {
    if (path.includes('before=')) {
      assert.match(path, /compact_events=1/)
      return Response.json(aOlder)
    }
    if (path.startsWith('/api/conversations/slow')) {
      init?.signal?.addEventListener('abort', () => { aborted = true; releasePending() })
      await slowWait
      throw new DOMException('Aborted', 'AbortError')
    }
    if (path.startsWith('/api/conversations/b')) return Response.json(bDetail)
    return Response.json(aNewest)
  })

  await store.select('a')
  assert.equal(store.selected?.messages.map(m => m.id).join(','), 'm2')
  await store.loadOlder()
  assert.equal(store.selected?.messages.map(m => m.id).join(','), 'm1,m2')

  // Fast switch aborts slow inflight request without setting an error.
  const slowPromise = store.select('slow')
  await store.select('b')
  await slowPromise
  assert.equal(aborted, true)
  assert.equal(store.error, '')
  assert.equal(store.selected?.conversation.id, 'b')

  // Returning to 'a' serves cached history immediately (selectingId stays null) and preserves older messages on SWR.
  await store.select('a')
  assert.equal(store.selectingId, null)
  assert.equal(store.selected?.messages.map(m => m.id).join(','), 'm1,m2')
})

test('concurrent runs stay isolated per conversation and stop() cancels without red error', async t => {
  setActivePinia(createPinia())
  const store = useConversations()
  const makeDetail = (id: string): ConversationDetail => ({
    conversation: { id, channel: 'web', title: id, updated_at: '2026-01-02T00:00:00Z', external_id: id, bot_id: 'bot', persona_id: 'bot', title_custom: false },
    messages: [],
    events: [],
  })
  const detailA = makeDetail('a')
  const detailB = makeDetail('b')
  let releaseA!: () => void
  const waitA = new Promise<void>(resolve => { releaseA = resolve })
  let abortedA = false

  t.mock.method(globalThis, 'fetch', async (path: string, init?: RequestInit) => {
    if (path === '/api/conversations/a/messages/stream') {
      init?.signal?.addEventListener('abort', () => { abortedA = true; releaseA() })
      await waitA
      throw new DOMException('Aborted', 'AbortError')
    }
    if (path === '/api/conversations/b/messages/stream') {
      return new Response('event: message.completed\ndata: {"text":"done b"}\n\n')
    }
    if (path.startsWith('/api/conversations/a')) return Response.json(detailA)
    if (path.startsWith('/api/conversations/b')) return Response.json(detailB)
    return Response.json([])
  })

  await store.select('a')
  const sendA = store.send('long task on a')
  assert.equal(store.isConversationRunning('a'), true)
  assert.equal(store.running, true)

  // Switch to 'b' while 'a' is running and send independently on 'b'.
  await store.select('b')
  assert.equal(store.running, false)
  await store.send('hello b')
  assert.equal(store.isConversationRunning('a'), true)
  assert.equal(store.isConversationRunning('b'), false)

  // Switch back to 'a' and trigger user stop().
  await store.select('a')
  assert.equal(store.running, true)
  store.stop('a')
  await sendA
  assert.equal(abortedA, true)
  assert.equal(store.running, false)
  assert.equal(store.error, '')
})
