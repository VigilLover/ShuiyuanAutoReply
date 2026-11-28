<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import { loadEventPayload } from '../api'
import EventDisclosure from './EventDisclosure.vue'

const props = defineProps<{
  text?: string
  conversationId?: string
  eventId?: number
  deferred?: boolean
  textLength?: number
}>()

const loadedText = ref<string | null>(null)
const loading = ref(false)
const loadError = ref('')

watch(() => [props.conversationId, props.eventId, props.text], () => {
  loadedText.value = null
  loading.value = false
  loadError.value = ''
})

const resolvedText = computed(() => loadedText.value ?? props.text ?? '')
const hasContent = computed(() =>
  Boolean(resolvedText.value.trim()) || Boolean(props.deferred && (props.textLength || 0) > 0),
)
const displayLength = computed(() =>
  resolvedText.value ? resolvedText.value.length : (props.textLength || 0),
)

async function ensureLoaded() {
  if (!props.deferred || loadedText.value !== null || loading.value || !props.conversationId || !props.eventId) return
  loading.value = true
  loadError.value = ''
  try {
    const payload = await loadEventPayload(props.conversationId, props.eventId)
    loadedText.value = typeof payload.text === 'string' ? payload.text : ''
  } catch (error) {
    loadError.value = String(error)
  } finally {
    loading.value = false
  }
}
</script>

<template>
  <EventDisclosure
    v-if="hasContent"
    class="reasoning-event"
    title="模型思考"
    :metadata="`${displayLength.toLocaleString()} 字符`"
    @expand="ensureLoaded"
  >
    <p v-if="loading" class="event-load-status">正在加载思考内容…</p>
    <p v-else-if="loadError" class="event-load-error">
      加载失败：{{ loadError }}
      <button type="button" class="text-action" @click="ensureLoaded">重试</button>
    </p>
    <pre v-else>{{ resolvedText }}</pre>
  </EventDisclosure>
</template>
