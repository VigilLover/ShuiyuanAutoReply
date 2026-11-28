<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import { loadEventPayload } from '../api'
import EventDisclosure from './EventDisclosure.vue'

type PromptMessage = {
  role?: string
  content?: unknown
  name?: string
  tool_call_id?: string
  tool_calls?: unknown
}

const props = withDefaults(defineProps<{
  payload: Record<string, unknown>
  open?: boolean
  conversationId?: string
  eventId?: number
  deferred?: boolean
}>(), { open: false, deferred: false })

const loadedPayload = ref<Record<string, unknown> | null>(null)
const loading = ref(false)
const loadError = ref('')

watch(() => [props.conversationId, props.eventId], () => {
  loadedPayload.value = null
  loading.value = false
  loadError.value = ''
})

async function ensureLoaded() {
  if (!props.deferred || loadedPayload.value || loading.value || !props.conversationId || !props.eventId) return
  loading.value = true
  loadError.value = ''
  try {
    loadedPayload.value = await loadEventPayload(props.conversationId, props.eventId)
  } catch (error) {
    loadError.value = String(error)
  } finally {
    loading.value = false
  }
}

watch(() => props.open, value => {
  if (value) void ensureLoaded()
}, { immediate: true })

const effectivePayload = computed(() => loadedPayload.value || props.payload)
const messages = computed<PromptMessage[]>(() =>
  Array.isArray(effectivePayload.value.messages) ? effectivePayload.value.messages as PromptMessage[] : [],
)

function roleLabel(role?: string) {
  return ({ system: 'SYSTEM', human: 'USER', ai: 'ASSISTANT', tool: 'TOOL' } as Record<string, string>)[role || ''] || (role || 'MESSAGE').toUpperCase()
}

function contentText(value: unknown) {
  if (typeof value === 'string') return value
  if (value == null) return ''
  return JSON.stringify(value, null, 2)
}
</script>

<template>
  <EventDisclosure
    class="prompt-event"
    title="已发送给模型的提示词"
    :metadata="`${effectivePayload.message_count ?? messages.length} 条消息 · ${effectivePayload.scope || 'unknown'}`"
    :open="open"
    @expand="ensureLoaded"
  >
    <p v-if="loading" class="event-load-status">正在加载提示词…</p>
    <p v-else-if="loadError" class="event-load-error">
      加载失败：{{ loadError }}
      <button type="button" class="text-action" @click="ensureLoaded">重试</button>
    </p>
    <div v-else-if="messages.length" class="prompt-message-list">
      <section v-for="(message, index) in messages" :key="index" class="prompt-message">
        <div class="prompt-message-role">
          <strong>{{ roleLabel(message.role) }}</strong>
          <small v-if="message.name">{{ message.name }}</small>
        </div>
        <pre>{{ contentText(message.content) }}</pre>
        <pre v-if="message.tool_calls" class="prompt-tool-calls">tool_calls: {{ contentText(message.tool_calls) }}</pre>
      </section>
    </div>
    <pre v-else class="prompt-fallback">{{ contentText(effectivePayload.summary || effectivePayload) }}</pre>
  </EventDisclosure>
</template>
