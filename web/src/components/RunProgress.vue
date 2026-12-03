<script setup lang="ts">
import { computed, reactive, watch } from 'vue'
import {
  PhCaretRight,
  PhCheckCircle,
  PhClock,
  PhImage,
  PhWarningCircle,
  PhWrench,
} from '@phosphor-icons/vue'
import { loadEventPayload, type RunEvent } from '../api'
import { STOP_REASON_LABELS, formatSeconds, formatTokens, groupRounds, runSummary, type Round, type ToolStep } from '../runs'
import BrandLoader from './BrandLoader.vue'
import PromptEvent from './PromptEvent.vue'
import ReasoningEvent from './ReasoningEvent.vue'

const props = defineProps<{
  events: RunEvent[]
  running?: boolean
  statusLabel?: string
  conversationId?: string
}>()

interface LoadedToolState {
  loading: boolean
  error: string
  arguments?: unknown
  output?: string
}

const loadedTools = reactive<Record<string, LoadedToolState>>({})

watch(() => props.conversationId, () => {
  for (const key of Object.keys(loadedTools)) delete loadedTools[key]
})

const rounds = computed(() => groupRounds(props.events))
const summary = computed(() => runSummary(props.events))
const completed = computed(() => !props.running && props.events.some(event => event.type === 'run.completed'))
const failed = computed(() => !props.running && props.events.some(event => event.type === 'run.failed'))
const currentRound = computed(() => rounds.value.at(-1))

const stageLabels: Record<string, string> = {
  'context.topic_loaded': '加载话题',
  'context.style_loaded': '检索历史发言',
  'context.forum_loaded': '加载论坛上下文',
  'memory.loaded': '加载长期记忆',
  'model.prompt_prepared': '准备模型输入',
  'model.started': '等待模型',
  'model.reasoning': '已收到模型思考',
  'model.web_tools': '服务端联网搜索',
  'model.completed': '模型响应完成',
  'model.failed': '模型响应无效或调用失败',
  'tool.started': '调用工具',
  'tool.completed': '工具执行完成',
  'tool.failed': '工具执行失败',
  'image.generated': '生成图片',
  'forum.image_uploaded': '上传论坛图片',
  'forum.reply_publishing': '正在发布回复',
  'forum.reply_published': '发布论坛回复',
  'run.completed': '处理完成',
  'run.failed': '处理失败',
  'run.needs_review': '发送结果待确认',
}

const currentStage = computed(() => {
  const last = props.events.at(-1)
  if (!last) return '准备处理'
  if (last.type === 'model.started') {
    const step = currentRound.value
    return step ? `第 ${step.index} 轮 · 等待模型${step.phase === 'final' ? '（收尾）' : ''}` : '等待模型'
  }
  if (last.type === 'tool.started') return `调用 ${String(last.payload?.name || '工具')}`
  return stageLabels[last.type] || last.type
})

function stringify(value: unknown): string {
  if (typeof value === 'string') return value
  if (value == null) return ''
  try { return JSON.stringify(value, null, 2) } catch { return String(value) }
}

function argsPreview(step: ToolStep): string {
  const args = step.arguments
  if (!args || typeof args !== 'object') return stringify(args)
  return Object.entries(args as Record<string, unknown>)
    .map(([key, value]) => `${key}=${typeof value === 'string' ? value : JSON.stringify(value)}`)
    .join('  ')
}

function prettyOutputText(output: string): string {
  try {
    return JSON.stringify(JSON.parse(output), null, 2)
  } catch {
    return output
  }
}

function toolArguments(step: ToolStep): unknown {
  const loaded = loadedTools[step.key]
  if (loaded && loaded.arguments !== undefined) return loaded.arguments
  return step.arguments
}

function toolOutput(step: ToolStep): string {
  const loaded = loadedTools[step.key]
  if (loaded && loaded.output !== undefined) return loaded.output
  return step.output
}

async function loadToolStep(step: ToolStep) {
  if (!props.conversationId) return
  if (!step.startDeferred && !step.endDeferred) return
  const state = (loadedTools[step.key] ||= { loading: false, error: '' })
  if (state.loading) return
  if ((!step.startDeferred || state.arguments !== undefined) && (!step.endDeferred || state.output !== undefined)) return
  state.loading = true
  state.error = ''
  try {
    const tasks: Promise<void>[] = []
    if (step.startDeferred && state.arguments === undefined && step.startEventId) {
      tasks.push(
        loadEventPayload(props.conversationId, step.startEventId).then(payload => {
          state.arguments = payload.arguments ?? ''
        }),
      )
    }
    if (step.endDeferred && state.output === undefined && step.endEventId) {
      tasks.push(
        loadEventPayload(props.conversationId, step.endEventId).then(payload => {
          state.output = String(payload.output ?? '')
        }),
      )
    }
    await Promise.all(tasks)
  } catch (error) {
    state.error = String(error)
  } finally {
    state.loading = false
  }
}

function onToolToggle(step: ToolStep, event: Event) {
  if ((event.currentTarget as HTMLDetailsElement).open) void loadToolStep(step)
}

function roundLabel(round: Round): string {
  if (round.failed) return `第 ${round.index} 轮 · 模型调用失败`
  if (round.phase === 'final') return `第 ${round.index} 轮 · 收尾回答`
  return `第 ${round.index} 轮${round.tools.length ? ` · ${round.tools.length} 次工具调用` : ' · 直接作答'}`
}

const stopLabel = computed(() => summary.value.stopReason ? (STOP_REASON_LABELS[summary.value.stopReason] || summary.value.stopReason) : '')
</script>

<template>
  <section class="run-progress" :class="{ complete: completed, running, failed }">
    <div class="run-progress-head">
      <BrandLoader v-if="running" compact />
      <PhWarningCircle v-else-if="failed" :size="17" class="run-icon-failed" />
      <PhCheckCircle v-else :size="17" class="run-icon-done" />
      <strong>{{ statusLabel || (running ? '正在执行' : completed ? '已执行' : failed ? '执行失败' : '执行已结束') }}</strong>
      <small v-if="running">{{ currentStage }}</small>
      <template v-else>
        <span class="run-stat"><PhClock :size="12" />{{ formatSeconds(summary.elapsed) }}</span>
        <span class="run-stat">{{ summary.rounds }} 轮 · {{ summary.queries }} 次查询</span>
        <span class="run-stat" :title="`输入 ${formatTokens(summary.inputTokens)} · 输出 ${formatTokens(summary.outputTokens)} · 推理 ${formatTokens(summary.reasoningTokens)} · 缓存命中 ${formatTokens(summary.cacheReadTokens)}`">
          {{ formatTokens(summary.inputTokens + summary.outputTokens) }} tokens
          <em v-if="summary.inputTokens">· 缓存 {{ Math.round((summary.cacheReadTokens / summary.inputTokens) * 100) }}%</em>
        </span>
        <span v-if="stopLabel" class="run-stat">{{ stopLabel }}</span>
      </template>
    </div>

    <details v-if="rounds.length" class="run-history" :open="running">
      <summary>
        <PhCaretRight class="history-caret" :size="13" />
        {{ running ? `已执行 ${rounds.length} 轮` : `查看 ${rounds.length} 轮执行过程` }}
      </summary>
      <ol class="run-round-list">
        <li v-for="round in rounds" :key="round.index" class="run-round" :class="{ failed: round.failed, final: round.phase === 'final' }">
          <header class="run-round-head">
            <strong>{{ roundLabel(round) }}</strong>
            <span v-if="round.elapsed !== undefined" class="run-round-stat"><PhClock :size="11" />{{ formatSeconds(round.elapsed) }}</span>
            <span v-if="round.inputTokens" class="run-round-stat" :title="`推理 ${formatTokens(round.reasoningTokens)} tokens`">
              ↓{{ formatTokens(round.inputTokens) }} ↑{{ formatTokens(round.outputTokens) }}
              <em v-if="round.cacheReadTokens">· 缓存 {{ formatTokens(round.cacheReadTokens) }}</em>
            </span>
          </header>
          <PromptEvent
            v-if="round.prompt"
            :payload="round.prompt.payload"
            :conversation-id="conversationId"
            :event-id="round.prompt.id"
            :deferred="round.prompt.payload_deferred"
            class="run-round-prompt"
          />
          <ReasoningEvent
            v-if="round.reasoning || (round.reasoningDeferred && round.reasoningLength)"
            :text="round.reasoning"
            :conversation-id="conversationId"
            :event-id="round.reasoningEventId"
            :deferred="round.reasoningDeferred"
            :text-length="round.reasoningLength"
            class="run-round-reasoning"
          />
          <p v-if="round.failed" class="run-round-error">{{ round.failed }}</p>
          <ul v-if="round.tools.length" class="run-tool-list">
            <li v-for="step in round.tools" :key="step.key" class="run-tool" :class="step.status">
              <details @toggle="onToolToggle(step, $event)">
                <summary>
                  <PhImage v-if="step.name === 'generate_image'" :size="13" />
                  <PhWrench v-else :size="13" />
                  <strong>{{ step.name }}</strong>
                  <code>{{ step.argsPreview ?? argsPreview(step) }}</code>
                  <span class="run-tool-meta">
                    <em v-if="step.elapsed !== undefined">{{ formatSeconds(step.elapsed) }}</em>
                    <em v-if="step.status === 'failed'" class="run-tool-failed">失败</em>
                    <em v-else-if="step.status === 'running'" class="run-tool-running">运行中</em>
                    <em v-else-if="step.status === 'unknown'">状态未确认</em>
                  </span>
                  <PhCaretRight class="step-caret" :size="12" />
                </summary>
                <p v-if="step.hint" class="run-tool-hint">{{ step.hint }}</p>
                <img
                  v-if="step.artifactId"
                  class="run-tool-image"
                  :src="`/api/artifacts/${step.artifactId}`"
                  alt="生成图片"
                  loading="lazy"
                />
                <p v-if="loadedTools[step.key]?.loading" class="event-load-status">正在加载工具详情…</p>
                <p v-else-if="loadedTools[step.key]?.error" class="event-load-error">
                  加载失败：{{ loadedTools[step.key]?.error }}
                  <button type="button" class="text-action" @click="loadToolStep(step)">重试</button>
                </p>
                <pre v-if="toolArguments(step)">{{ stringify(toolArguments(step)) }}</pre>
                <pre v-if="toolOutput(step)">{{ prettyOutputText(toolOutput(step)) }}</pre>
                <pre v-else-if="step.outputPreview">{{ step.outputPreview }}</pre>
              </details>
            </li>
          </ul>
        </li>
      </ol>
    </details>
  </section>
</template>
