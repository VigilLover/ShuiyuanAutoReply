import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import test from 'node:test'
import { compileScript, parse } from '@vue/compiler-sfc'
import { createRenderer, h, nextTick, ref } from 'vue'
import ts from 'typescript'

const require = createRequire(import.meta.url)
const moduleCache = new Map<string, Record<string, any>>()
function loadTsModule(relativePath: string): Record<string, any> {
  const cached = moduleCache.get(relativePath)
  if (cached) return cached
  const code = readFileSync(new URL(relativePath, import.meta.url), 'utf8')
  const js = ts.transpileModule(code, { compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022 } }).outputText
  const exports: Record<string, any> = {}
  moduleCache.set(relativePath, exports)
  new Function('require', 'exports', js)((name: string) => require(name), exports)
  return exports
}
function loadComponent(filename: string): Record<string, any> {
  const { descriptor } = parse(readFileSync(new URL(`../src/components/${filename}`, import.meta.url), 'utf8'))
  const compiled = compileScript(descriptor, { id: filename, inlineTemplate: true })
  const js = ts.transpileModule(compiled.content, { compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022 } }).outputText
  const exports: Record<string, any> = {}
  new Function('require', 'exports', js)((name: string) => {
    if (name === '@phosphor-icons/vue') return { PhCaretRight: () => h('svg') }
    if (name === '../api') return loadTsModule('../src/api.ts')
    if (name.startsWith('./') && name.endsWith('.vue')) return loadComponent(name.slice(2))
    return require(name)
  }, exports)
  return exports
}

const { clearEventPayloadCache } = loadTsModule('../src/api.ts')
const ReasoningEvent = loadComponent('ReasoningEvent.vue').default
const PromptEvent = loadComponent('PromptEvent.vue').default

type Element = { tag: string; children: Element[]; props: Record<string, any>; text: string; parent?: Element }
const element = (tag: string, text = ''): Element => ({ tag, text, children: [], props: {} })
const renderer = createRenderer<Element, Element>({
  createElement: tag => element(tag),
  createText: text => element('#text', text),
  createComment: text => element('#comment', text),
  setText: (node, text) => { node.text = text },
  setElementText: (node, text) => { node.text = text; node.children = [] },
  patchProp: (node, key, _previous, value) => { node.props[key] = value },
  insert(node, parent, anchor = null) {
    if (node.parent) node.parent.children.splice(node.parent.children.indexOf(node), 1)
    const index = anchor ? parent.children.indexOf(anchor) : -1
    parent.children.splice(index < 0 ? parent.children.length : index, 0, node)
    node.parent = parent
  },
  remove(node) { if (node.parent) node.parent.children.splice(node.parent.children.indexOf(node), 1) },
  parentNode: node => node.parent || null,
  nextSibling: node => node.parent?.children[node.parent.children.indexOf(node) + 1] || null,
})
function find(node: Element, tag: string): Element | undefined {
  return node.tag === tag ? node : node.children.map(child => find(child, tag)).find(Boolean)
}

test('reasoning starts collapsed, mounts the full escaped text on expand, and unmounts on collapse', async () => {
  const text = '<img src=x onerror=alert(1)>\n'.repeat(5000)
  const root = element('root')
  const app = renderer.createApp({ render: () => h(ReasoningEvent, { text }) })
  app.mount(root)
  const details = find(root, 'details')!
  assert.ok(details)
  assert.equal(Boolean(details.props.open), false)
  assert.equal(find(root, 'pre'), undefined)
  details.props.onToggle({ currentTarget: { open: true } })
  await nextTick()
  assert.equal(find(root, 'pre')?.text, text)
  assert.equal(find(root, 'img'), undefined)
  details.props.onToggle({ currentTarget: { open: false } })
  await nextTick()
  assert.equal(find(root, 'pre'), undefined)
  app.unmount()
})

test('missing or whitespace-only reasoning does not render a disclosure', () => {
  const root = element('root')
  const app = renderer.createApp({ render: () => h(ReasoningEvent, { text: ' \n ' }) })
  app.mount(root)
  assert.equal(find(root, 'details'), undefined)
  app.unmount()
})

test('prompt disclosures preserve controlled open state and render message text safely', async () => {
  const open = ref(true)
  const text = '<img src=x onerror=alert(1)>\n原始提示词'
  const root = element('root')
  const app = renderer.createApp({ render: () => h(PromptEvent, {
    open: open.value,
    payload: { messages: [{ role: 'human', content: text }], scope: 'forum' },
  }) })
  app.mount(root)
  assert.equal(find(root, 'details')?.props.open, true)
  assert.equal(find(root, 'pre')?.text, text)
  assert.equal(find(root, 'img'), undefined)
  open.value = false
  await nextTick()
  assert.equal(find(root, 'details')?.props.open, false)
  assert.equal(find(root, 'pre'), undefined)
  open.value = true
  await nextTick()
  assert.equal(find(root, 'pre')?.text, text)
  app.unmount()
})

test('deferred reasoning and prompt payloads fetch on expand and render full text', async t => {
  clearEventPayloadCache()
  const fetch = t.mock.method(globalThis, 'fetch', async (path: string) => {
    if (path === '/api/conversations/c1/events/10') {
      return Response.json({ id: 10, run_id: 'r', type: 'model.reasoning', created_at: '', payload: { text: '完整延迟思考' } })
    }
    if (path === '/api/conversations/c1/events/11') {
      return Response.json({ id: 11, run_id: 'r', type: 'model.prompt_prepared', created_at: '', payload: { scope: 'web', message_count: 1, messages: [{ role: 'human', content: '完整提示词' }] } })
    }
    throw new Error(`unexpected ${path}`)
  })

  const root1 = element('root')
  const app1 = renderer.createApp({
    render: () => h(ReasoningEvent, { conversationId: 'c1', eventId: 10, deferred: true, textLength: 6 }),
  })
  app1.mount(root1)
  const reasoningDetails = find(root1, 'details')!
  assert.ok(reasoningDetails)
  assert.equal(fetch.mock.callCount(), 0)
  reasoningDetails.props.onToggle({ currentTarget: { open: true } })
  await new Promise(resolve => setTimeout(resolve, 0))
  await nextTick()
  assert.equal(find(root1, 'pre')?.text, '完整延迟思考')
  app1.unmount()

  const root2 = element('root')
  const app2 = renderer.createApp({
    render: () => h(PromptEvent, { conversationId: 'c1', eventId: 11, deferred: true, payload: { scope: 'web', message_count: 1 } }),
  })
  app2.mount(root2)
  const promptDetails = find(root2, 'details')!
  promptDetails.props.onToggle({ currentTarget: { open: true } })
  await new Promise(resolve => setTimeout(resolve, 0))
  await nextTick()
  assert.equal(find(root2, 'pre')?.text, '完整提示词')
  assert.equal(fetch.mock.callCount(), 2)
  app2.unmount()
  clearEventPayloadCache()
})
