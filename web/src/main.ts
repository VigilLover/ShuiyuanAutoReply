import { createApp } from 'vue'
import { createPinia } from 'pinia'
import { createRouter, createWebHistory } from 'vue-router'
import App from './App.vue'
import ChatView from './views/ChatView.vue'
import SettingsView from './views/SettingsView.vue'
import './style.css'

const router = createRouter({
  history: createWebHistory(),
  routes: [
    { path: '/', component: ChatView },
    { path: '/web/:id?', component: ChatView },
    { path: '/forum/:id?', component: ChatView },
    { path: '/settings', component: SettingsView },
  ],
})

createApp(App).use(createPinia()).use(router).mount('#app')
