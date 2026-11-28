<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { RouterLink } from 'vue-router'
import {
  PhArrowUp,
  PhBroom,
  PhCaretDown,
  PhGearSix,
  PhImages,
  PhMagnifyingGlass,
  PhPencilSimple,
  PhPlus,
  PhPlusCircle,
  PhRobot,
  PhShieldCheck,
  PhSidebarSimple,
  PhTrash,
  PhUserCircle,
  PhX,
} from '@phosphor-icons/vue'
import BrandLoader from '../components/BrandLoader.vue'
import MarkdownContent from '../components/MarkdownContent.vue'
import PromptEvent from '../components/PromptEvent.vue'
import ReasoningEvent from '../components/ReasoningEvent.vue'
import RunProgress from '../components/RunProgress.vue'
import ForumConversation from '../components/ForumConversation.vue'
import { useForumMonitor } from '../stores/forum'
import { activeRun, mergeRun, type ForumRun } from '../forum'
import { EVENT_CATEGORIES, eventCategory } from '../runs'
import type { RunEvent } from '../api'
import { useConversations } from '../stores/conversations'

const store = useConversations()
const forum = useForumMonitor()
const input = ref('')
const editing = ref(false)
const title = ref('')
const activeTab = ref<'chat' | 'trace'>('chat')
const traceFilter = ref('')
const traceCategories = [...new Set(Object.values(EVENT_CATEGORIES))]
const sessionMenuOpen = ref(false)
const sidebarCollapsed = ref(false)
const messagesElement = ref<HTMLElement | null>(null)
const composerTextarea = ref<HTMLTextAreaElement | null>(null)
const composerDock = ref<HTMLElement | null>(null)
const composerSpace = ref(190)
const fileInput = ref<HTMLInputElement | null>(null)
const selectedImages = ref<Array<{ file: File; url: string }>>([])
const uploadError = ref('')
const dragActive = ref(false)
const dragDepth = ref(0)
const lightboxUrl = ref('')
const composerIsComposing = ref(false)
let searchTimer: number | undefined
let composerResizeObserver: ResizeObserver | undefined

const channelLabel = computed(() => store.channel === 'web' ? '网页对话' : '论坛记录')
const forumRuns = computed(() => {
  const runs: Record<string, ForumRun> = {}
  for (const run of store.selected?.runs || []) mergeRun(runs, run)
  for (const run of Object.values(forum.runs)) {
    if (run.conversation_id === store.selected?.conversation.id) mergeRun(runs, run)
  }
  return Object.values(runs)
})
const runsById = computed(() => {
  const map: Record<string, ForumRun> = {}
  for (const run of forumRuns.value) map[run.id] = run
  return map
})
// One pass over the live runs instead of forum.counts() per sidebar row.
const forumCounts = computed(() => {
  const map: Record<string, { queued: number; running: number }> = {}
  for (const run of Object.values(forum.runs)) {
    if (!activeRun(run)) continue
    const entry = map[run.conversation_id] ||= { queued: 0, running: 0 }
    if (run.status === 'queued') entry.queued += 1
    else entry.running += 1
  }
  return map
})
const selectedEvents = computed(() => {
  const saved = store.selected?.events || []
  const live = store.channel === 'forum'
    ? forumRuns.value.flatMap(run => forum.events[run.id] || [])
    : store.liveEvents.filter(event => event.run_id)
  return [...new Map([...saved, ...live].map(event => [event.id, event])).values()].sort((a, b) => a.id - b.id)
})
const filteredEvents = computed(() => traceFilter.value ? selectedEvents.value.filter(event => eventCategory(event.type) === traceFilter.value) : selectedEvents.value)
const eventsByRun = computed(() => {
  const grouped: Record<string, RunEvent[]> = {}
  for (const event of store.selected?.events || []) {
    if (event.run_id) (grouped[event.run_id] ||= []).push(event)
  }
  return grouped
})
const shellStyle = computed(() => ({ '--composer-space': `${composerSpace.value}px` }))
const personaId = computed(() => store.selected?.conversation.persona_id || store.conversations[0]?.persona_id || 'persona')
const personaLabel = computed(() => personaId.value.toUpperCase())

onMounted(async () => {
  await store.load()
  if (!store.selected && store.conversations.length) {
    const saved = sessionStorage.getItem('shuiyuan.monitor.selected')
    await store.select((store.conversations.find(item => item.id === saved) || store.conversations[0]).id)
  }
  if (store.channel === 'forum') void forum.start()
  await nextTick()
  observeComposer()
  resizeComposer()
  window.addEventListener('resize', resizeComposer)
})

onBeforeUnmount(() => {
  forum.stop()
  window.clearTimeout(searchTimer)
  composerResizeObserver?.disconnect()
  window.removeEventListener('resize', resizeComposer)
  selectedImages.value.forEach(image => URL.revokeObjectURL(image.url))
})

watch(() => store.selected?.conversation.title, value => {
  title.value = value || ''
  sessionMenuOpen.value = false
})
watch(() => [store.selected?.messages.length, selectedEvents.value.length, forumRuns.value.length], () => {
  const el = messagesElement.value
  if (!el || el.scrollHeight - el.scrollTop - el.clientHeight < 100) nextTick(scrollToBottom)
})
watch(() => store.selected?.runs, runs => forum.ingest(runs || []))
watch(() => store.channel, channel => {
  sessionStorage.setItem('shuiyuan.monitor.channel', channel)
  if (channel !== 'forum') forum.stop()
})
watch(() => store.selected?.conversation.id, () => nextTick(() => {
  observeComposer()
  resizeComposer()
  scrollToBottom()
}))
watch(() => store.selected?.conversation.channel, () => nextTick(() => {
  observeComposer()
  resizeComposer()
}))
watch(input, () => nextTick(resizeComposer))

async function switchChannel(channel: 'web' | 'forum') {
  forum.stop()
  await store.switchChannel(channel)
  if (channel === 'forum' && store.channel === channel) void forum.start()
}

async function createConversation() {
  if (store.channel !== 'web') {
    store.channel = 'web'
    store.selected = null
  }
  await store.create()
  activeTab.value = 'chat'
}

async function selectConversation(conversationId: string) {
  activeTab.value = 'chat'
  await store.select(conversationId)
  await nextTick()
  scrollToBottom()
}

async function send() {
  const value = input.value.trim()
  if ((!value && !selectedImages.value.length) || store.running) return
  const images = selectedImages.value
  const files = images.map(image => image.file)
  input.value = ''
  selectedImages.value = []
  uploadError.value = ''
  try {
    await store.send(value, files)
  } finally {
    images.forEach(image => URL.revokeObjectURL(image.url))
  }
}

function handleComposerKeydown(event: KeyboardEvent) {
  if (event.key !== 'Enter' || event.shiftKey || event.ctrlKey || event.altKey || event.metaKey) return
  // Enter confirms the current candidate while a Chinese/Japanese/Korean IME
  // is composing. keyCode 229 covers browsers that do not set isComposing.
  if (composerIsComposing.value || event.isComposing || event.keyCode === 229) return
  event.preventDefault()
  void send()
}

const acceptedImageTypes = new Set(['image/jpeg', 'image/png', 'image/gif', 'image/webp'])
const maxImageBytes = 20 * 1024 * 1024

function addFiles(files: File[]) {
  uploadError.value = ''
  const remaining = Math.max(0, 20 - selectedImages.value.length)
  if (files.length > remaining) uploadError.value = '每条消息最多添加 20 张图片'
  for (const file of files.slice(0, remaining)) {
    if (!acceptedImageTypes.has(file.type)) {
      uploadError.value = `${file.name} 不是支持的图片格式`
      continue
    }
    if (file.size > maxImageBytes) {
      uploadError.value = `${file.name} 超过 20MB`
      continue
    }
    const duplicate = selectedImages.value.some(item =>
      item.file.name === file.name && item.file.size === file.size && item.file.lastModified === file.lastModified,
    )
    if (!duplicate) selectedImages.value.push({ file, url: URL.createObjectURL(file) })
  }
  nextTick(() => { observeComposer(); resizeComposer() })
}

function chooseFiles(event: Event) {
  const target = event.target as HTMLInputElement
  addFiles(Array.from(target.files || [])); target.value = ''
}

function removeImage(index: number) {
  const [removed] = selectedImages.value.splice(index, 1)
  if (removed) URL.revokeObjectURL(removed.url)
}

function hasDraggedFiles(event: DragEvent) {
  return Array.from(event.dataTransfer?.types || []).includes('Files')
}

function dragEnter(event: DragEvent) {
  if (store.selected?.conversation.channel !== 'web' || !hasDraggedFiles(event)) return
  dragDepth.value += 1; dragActive.value = true
}

function dragLeave() {
  dragDepth.value = Math.max(0, dragDepth.value - 1)
  if (!dragDepth.value) dragActive.value = false
}

function dropFiles(event: DragEvent) {
  dragDepth.value = 0; dragActive.value = false
  if (store.selected?.conversation.channel !== 'web') return
  addFiles(Array.from(event.dataTransfer?.files || []))
}

function pasteImages(event: ClipboardEvent) {
  const files = Array.from(event.clipboardData?.files || []).filter(file => file.type.startsWith('image/'))
  if (files.length) { event.preventDefault(); addFiles(files) }
}

async function rename() {
  if (!title.value.trim()) return
  await store.rename(title.value.trim())
  editing.value = false
}

async function removeConversation() {
  if (window.confirm('永久删除本地对话记录和关联图片？此操作不可撤销。')) await store.remove()
}

function searchConversations() {
  window.clearTimeout(searchTimer)
  searchTimer = window.setTimeout(() => store.load(), 250)
}

function eventsForMessage(runId?: string) {
  return runId ? eventsByRun.value[runId] || [] : []
}

function eventSummary(payload: Record<string, unknown>) {
  const text = JSON.stringify(payload)
  return text.length > 260 ? `${text.slice(0, 260)}…` : text
}

function observeComposer() {
  composerResizeObserver?.disconnect()
  const dock = composerDock.value
  if (!dock) return

  const updateSpace = () => {
    const nextSpace = Math.ceil(dock.getBoundingClientRect().height) + 14
    const messages = messagesElement.value
    const pinnedToBottom = !messages || messages.scrollHeight - messages.scrollTop - messages.clientHeight < 72
    composerSpace.value = nextSpace
    if (pinnedToBottom) nextTick(scrollToBottom)
  }

  composerResizeObserver = new ResizeObserver(updateSpace)
  composerResizeObserver.observe(dock)
  updateSpace()
}

function resizeComposer() {
  const textarea = composerTextarea.value
  if (!textarea) return

  const messages = messagesElement.value
  const pinnedToBottom = !messages || messages.scrollHeight - messages.scrollTop - messages.clientHeight < 72
  const maxHeight = Math.min(180, Math.max(120, Math.floor(window.innerHeight * 0.3)))
  textarea.style.height = 'auto'
  textarea.style.height = `${Math.min(textarea.scrollHeight, maxHeight)}px`
  textarea.style.overflowY = textarea.scrollHeight > maxHeight ? 'auto' : 'hidden'
  if (pinnedToBottom) requestAnimationFrame(scrollToBottom)
}

function scrollToBottom() {
  if (messagesElement.value) messagesElement.value.scrollTop = messagesElement.value.scrollHeight
}

let olderTimer: number | undefined

// Reaching the top pulls one older window and keeps the visible content in place.
async function loadOlder() {
  const el = messagesElement.value
  if (!el || !store.selected?.has_more || store.loadingOlder) return
  if (el.scrollTop > 200) return
  const height = el.scrollHeight
  await store.loadOlder()
  await nextTick()
  const next = messagesElement.value
  if (next) next.scrollTop += next.scrollHeight - height
}

function onMessagesScroll() {
  if (olderTimer) return
  olderTimer = window.setTimeout(() => {
    olderTimer = undefined
    void loadOlder()
  }, 80)
}
</script>

<template>
  <main
    class="harness-shell" :class="{ 'sidebar-collapsed': sidebarCollapsed }" :style="shellStyle"
    @dragenter.prevent="dragEnter" @dragover.prevent @dragleave.prevent="dragLeave" @drop.prevent="dropFiles"
  >
    <aside class="harness-sidebar">
      <div class="harness-brand">
        <div class="brand-identity" aria-label="Shuiyuan AutoReply">
          <img class="brand-lockup" src="/assets/brand-lockup.svg" alt="Shuiyuan AutoReply" />
          <span class="persona-badge" :title="`当前 persona：${personaId}`">{{ personaLabel }}</span>
        </div>
        <button class="icon-button sidebar-toggle" :aria-label="sidebarCollapsed ? '展开侧栏' : '收起侧栏'" @click="sidebarCollapsed = !sidebarCollapsed">
          <PhSidebarSimple :size="20" />
        </button>
      </div>

      <button class="new-session" aria-label="新对话" @click="createConversation">
        <PhPlusCircle :size="21" /> <span>新对话</span>
      </button>

      <div class="channel-switch">
        <button :class="{ active: store.channel === 'web' }" @click="switchChannel('web')">网页对话</button>
        <button :class="{ active: store.channel === 'forum' }" @click="switchChannel('forum')">论坛记录</button>
      </div>
      <label class="sidebar-search">
        <PhMagnifyingGlass :size="16" />
        <input v-model="store.search" placeholder="搜索会话" @input="searchConversations" />
      </label>

      <div class="session-list">
        <button
          v-for="item in store.conversations"
          :key="item.id"
          class="session-item"
          :class="{ selected: (store.selectingId || store.selected?.conversation.id) === item.id, loading: store.selectingId === item.id }"
          :aria-label="item.title"
          :title="item.title"
          @click="selectConversation(item.id)"
        >
          <span>{{ item.title }}</span>
          <small v-if="store.channel === 'forum' && (forumCounts[item.id]?.queued || forumCounts[item.id]?.running)" class="forum-sidebar-count">
            {{ forumCounts[item.id]?.running || 0 }} 执行 · {{ forumCounts[item.id]?.queued || 0 }} 排队
          </small>
          <small v-else>{{ new Date(item.updated_at).toLocaleDateString() }}</small>
        </button>
        <p v-if="!store.loading && !store.conversations.length" class="empty-small">暂无{{ channelLabel }}</p>
        <button v-if="store.hasMore" class="load-more" @click="store.load(true)">加载更多</button>
      </div>

      <RouterLink class="settings-link" to="/settings" aria-label="设置"><PhGearSix :size="20" /><span>设置</span></RouterLink>
    </aside>

    <section v-if="store.selected || store.selectingId" class="harness-workspace">
      <header v-if="store.selected" class="workspace-topbar">
        <div class="workspace-title">
          <div class="title-line">
            <input
              v-if="editing"
              v-model="title"
              class="title-editor"
              autofocus
              @keyup.enter="rename"
              @keyup.esc="editing = false"
              @blur="rename"
            />
            <h1 v-else @dblclick="store.selected.conversation.channel === 'web' && (editing = true)">
              {{ store.selected.conversation.title }}
            </h1>
            <span class="runtime-pill">{{ store.selected.conversation.channel === 'web' ? 'WEB' : 'FORUM · READ ONLY' }}</span>
          </div>
          <label v-if="store.channel === 'forum'" class="forum-topic-picker">
            <span>切换话题</span>
            <select :value="store.selected.conversation.id" @change="selectConversation(($event.target as HTMLSelectElement).value)">
              <option v-for="item in store.conversations" :key="item.id" :value="item.id">{{ item.title }} · {{ forumCounts[item.id]?.running || 0 }} 执行 / {{ forumCounts[item.id]?.queued || 0 }} 排队</option>
            </select>
          </label>
          <div class="view-tabs">
            <button :class="{ active: activeTab === 'chat' }" @click="activeTab = 'chat'">对话</button>
            <button :class="{ active: activeTab === 'trace' }" @click="activeTab = 'trace'">轨迹 <span>{{ selectedEvents.length }}</span></button>
          </div>
        </div>
        <div class="workspace-actions">
          <button class="session-log-button" @click="sessionMenuOpen = !sessionMenuOpen">会话管理 <PhCaretDown :size="14" /></button>
          <div v-if="sessionMenuOpen" class="session-menu">
            <button v-if="store.selected.conversation.channel === 'web'" @click="editing = true; sessionMenuOpen = false"><PhPencilSimple :size="16" />重命名</button>
            <button @click="store.clear(); sessionMenuOpen = false"><PhBroom :size="16" />清除模型上下文</button>
            <button class="danger" @click="sessionMenuOpen = false; removeConversation()"><PhTrash :size="16" />永久删除本地记录</button>
          </div>
        </div>
      </header>
      <header v-else class="workspace-topbar" aria-hidden="true"></header>

      <div v-if="store.selectingId" class="view-loading" role="status" aria-live="polite">
        <BrandLoader />
        <p>正在加载对话…</p>
        <div class="view-loading-lines" aria-hidden="true"><span></span><span></span><span></span></div>
      </div>

      <div v-else-if="activeTab === 'chat'" ref="messagesElement" class="harness-messages" @scroll.passive="onMessagesScroll">
        <div class="message-stream">
          <p v-if="store.loadingOlder" class="forum-connection" role="status">正在加载更早的记录…</p>
          <p v-if="store.channel === 'forum' && forum.connection" class="forum-connection" role="status">{{ forum.connection }}</p>
          <ForumConversation v-if="store.channel === 'forum'" :runs="forumRuns" :messages="store.selected?.messages || []" :events="selectedEvents" :conversation-id="store.selected?.conversation.id" @preview="lightboxUrl = $event" />
          <template v-else>
          <template v-for="message in store.selected?.messages || []" :key="message.id">
            <div v-if="message.role === 'system'" class="system-message">
              <div class="system-divider" :class="{ failed: message.status === 'failed' }">
                <span></span><p>{{ message.content }}</p><span></span>
              </div>
              <RunProgress
                v-if="message.status === 'failed' && eventsForMessage(message.run_id).length"
                :events="eventsForMessage(message.run_id)"
                :conversation-id="store.selected?.conversation.id"
              />
            </div>
            <article v-else class="message-entry" :class="message.role">
              <div class="message-meta">
                <span class="message-avatar"><PhUserCircle v-if="message.role === 'user'" :size="19" /><PhRobot v-else :size="19" /></span>
                <div>
                  <strong>{{ message.role === 'user' ? '你' : 'Shuiyuan Bot' }}</strong>
                  <small>{{ new Date(message.created_at).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }) }}</small>
                </div>
              </div>
              <div class="message-content" :class="{ 'user-surface': message.role === 'user' }">
                <MarkdownContent
                  :content="message.content"
                  :attachments="message.attachments"
                  :show-unreferenced-attachments="message.role === 'user' && store.selected?.conversation.channel === 'web'"
                  @preview="lightboxUrl = $event"
                />
                <RunProgress
                  v-if="message.role === 'assistant' && eventsForMessage(message.run_id).length"
                  :events="eventsForMessage(message.run_id)"
                  :conversation-id="store.selected?.conversation.id"
                />
              </div>
            </article>
          </template>

          <RunProgress v-if="store.running || store.liveEvents.length" :events="store.liveEvents" :running="store.running" :conversation-id="store.selected?.conversation.id" />
          </template>
          <div v-if="store.error" class="request-error">
            <div><strong>请求失败</strong><p>{{ store.error }}</p></div>
            <button v-if="store.lastFailedMessage || store.lastFailedFiles.length" @click="store.send(store.lastFailedMessage, store.lastFailedFiles)">重试</button>
          </div>
        </div>
      </div>

      <div v-else class="trace-view">
        <div class="trace-toolbar">
          <span>执行事件</span><small>{{ filteredEvents.length }} / {{ selectedEvents.length }}</small>
          <div class="trace-filter" role="tablist" aria-label="按类型筛选">
            <button :class="{ active: !traceFilter }" @click="traceFilter = ''">全部</button>
            <button v-for="category in traceCategories" :key="category" :class="{ active: traceFilter === category }" @click="traceFilter = category">{{ category }}</button>
          </div>
        </div>
        <div v-if="filteredEvents.length || store.selected?.events_has_more" class="trace-table">
          <button v-if="store.selected?.events_has_more" class="load-more" @click="store.loadOlderEvents()">加载更早的事件</button>
          <div v-for="event in filteredEvents" :key="event.id" class="trace-table-row">
            <time>{{ new Date(event.created_at).toLocaleTimeString() }}</time>
            <span class="event-kind"><small v-if="store.channel === 'forum'">#{{ runsById[event.run_id]?.request.post_number || '历史' }} · </small>{{ event.type }}</span>
            <PromptEvent
              v-if="event.type === 'model.prompt_prepared'"
              :payload="event.payload"
              :conversation-id="store.selected?.conversation.id"
              :event-id="event.id"
              :deferred="event.payload_deferred"
            />
            <ReasoningEvent
              v-else-if="event.type === 'model.reasoning' && (typeof event.payload.text === 'string' || (event.payload_deferred && Number(event.payload.text_length) > 0))"
              :text="typeof event.payload.text === 'string' ? event.payload.text : ''"
              :conversation-id="store.selected?.conversation.id"
              :event-id="event.id"
              :deferred="event.payload_deferred"
              :text-length="typeof event.payload.text_length === 'number' ? event.payload.text_length : undefined"
            />
            <code v-else>{{ eventSummary(event.payload) }}</code>
          </div>
        </div>
        <div v-else class="trace-empty">当前会话还没有执行轨迹。</div>
      </div>

      <div v-if="store.selected" ref="composerDock" class="composer-dock">
        <form v-if="store.selected.conversation.channel === 'web'" class="harness-composer" @submit.prevent="send">
          <div v-if="selectedImages.length" class="composer-attachments">
            <div v-for="(image, index) in selectedImages" :key="image.url" class="composer-thumbnail" :title="image.file.name">
              <img :src="image.url" :alt="image.file.name" />
              <button type="button" aria-label="移除图片" @click="removeImage(index)"><PhX :size="12" weight="bold" /></button>
            </div>
          </div>
          <p v-if="uploadError" class="upload-error">{{ uploadError }}</p>
          <textarea
            ref="composerTextarea"
            v-model="input"
            rows="1"
            placeholder="给智能体发送消息"
            @paste="pasteImages"
            @input="resizeComposer"
            @compositionstart="composerIsComposing = true"
            @compositionend="composerIsComposing = false"
            @blur="composerIsComposing = false"
            @keydown="handleComposerKeydown"
          ></textarea>
          <div class="composer-bottom">
            <input ref="fileInput" class="visually-hidden" type="file" accept="image/jpeg,image/png,image/gif,image/webp" multiple @change="chooseFiles" />
            <button class="composer-add" type="button" aria-label="添加图片" :disabled="store.running || selectedImages.length >= 20" @click="fileInput?.click()"><PhPlus :size="18" weight="bold" /></button>
            <span class="permission-chip"><PhShieldCheck :size="16" /> 小狼bot运行中ψ(｀∇´)ψ</span>
            <span class="composer-model-chip">DeepSeek V4 Flash Vision · {{ store.running ? '运行中' : '就绪' }}</span>
            <button class="composer-send" :disabled="store.running || (!input.trim() && !selectedImages.length)" aria-label="发送消息"><PhArrowUp :size="19" weight="bold" /></button>
          </div>
        </form>
        <div v-else class="readonly-dock">论坛自动回复记录为只读，无法从网页创建回复。</div>
      </div>
    </section>

    <section v-else class="harness-workspace empty-workspace">
      <div class="empty-content">
        <PhRobot class="empty-logo" :size="32" />
        <h1>Shuiyuan Auto Reply</h1>
        <p>选择一段会话，或新建网页对话。</p>
        <button @click="createConversation"><PhPlusCircle :size="18" /> 新建对话</button>
      </div>
    </section>

    <div v-if="dragActive" class="image-drop-overlay" aria-hidden="true">
      <div class="image-drop-content">
        <span class="image-drop-icon"><PhImages :size="54" weight="duotone" /></span>
        <strong>图片拖动到此处即可添加</strong>
        <small>最多 20 张，每张 20MB</small>
      </div>
    </div>

    <div v-if="lightboxUrl" class="image-lightbox" role="dialog" aria-modal="true" @click.self="lightboxUrl = ''">
      <button type="button" aria-label="关闭预览" @click="lightboxUrl = ''"><PhX :size="22" /></button>
      <img :src="lightboxUrl" alt="图片大图预览" />
    </div>
  </main>
</template>
