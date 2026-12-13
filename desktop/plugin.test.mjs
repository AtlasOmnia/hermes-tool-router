// Run: node --test desktop/plugin.test.mjs   (needs react, react-dom and jsdom; see README)
import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { createRequire } from 'node:module'
import { pathToFileURL } from 'node:url'
import test from 'node:test'

const NM = process.env.HERMES_DESKTOP_NODE_MODULES
const req = createRequire(NM ? `${NM}/` : import.meta.url)
const { JSDOM } = req('jsdom')
const dom = new JSDOM('<!doctype html><div id="root"></div>', { pretendToBeVisual: true })
globalThis.window = dom.window
globalThis.document = dom.window.document
Object.defineProperty(globalThis, 'navigator', { value: dom.window.navigator, configurable: true })
globalThis.HTMLElement = dom.window.HTMLElement
globalThis.IS_REACT_ACT_ENVIRONMENT = true

const React = req('react')
const { act } = React
const { createRoot } = req('react-dom/client')
globalThis.__REACT__ = React
globalThis.__JSX__ = req('react/jsx-runtime')

const dataModule = source => `data:text/javascript;base64,${Buffer.from(source).toString('base64')}`

const sdk = dataModule(`
  const R = globalThis.__REACT__
  const h = R.createElement
  export const COMPOSER_AREAS = { actions: 'composer.actions' }
  export const Button = ({ children, ...p }) => h('button', { type: 'button', ...p }, children)
  export const Checkbox = ({ checked, disabled, onCheckedChange, className, ...p }) =>
    h('input', { type: 'checkbox', checked: !!checked, disabled, onChange: e => onCheckedChange?.(e.target.checked), ...p })
  export const Input = p => h('input', p)
  export const Dialog = ({ open, children }) => (open ? h('div', { 'data-dialog': '1' }, children) : null)
  export const DialogContent = ({ children, className, ...p }) => h('div', p, children)
  export const DialogHeader = ({ children }) => h('div', null, children)
  export const DialogTitle = ({ children }) => h('h2', null, children)
  export const DialogDescription = ({ children }) => h('p', null, children)
  export const DialogFooter = ({ children }) => h('div', { 'data-footer': '1' }, children)
  export const Codicon = ({ name }) => h('i', { 'data-icon': name })
  export const Popover = ({ children }) => h('div', { 'data-popover': '1' }, children)
  export const PopoverTrigger = ({ children }) => children
  export const PopoverContent = ({ children }) => h('div', { 'data-popover-content': '1' }, children)
  export const Separator = () => h('hr')
  export const cn = (...v) => v.filter(Boolean).join(' ')
  export const haptic = () => {}
  const atom = key => ({ key, get: () => globalThis.__STATE__[key] })
  export const host = {
    composer: { submit: (target, text) => globalThis.__SUBMIT__(target, text) },
    state: { focusedSessionId: atom('focusedSessionId'), focusedSessionProfile: atom('focusedSessionProfile') },
    request: (m, p) => globalThis.__REQUEST__(m, p),
    requestProfile: (profile, m, p) => { globalThis.__CALLS__.push(['@' + profile]); return globalThis.__REQUEST__(m, p) },
    notify: n => globalThis.__NOTES__.push(n),
    onEvent: (type, fn) => { globalThis.__EVENTS__[type] = fn; return () => { delete globalThis.__EVENTS__[type] } }
  }
  export const useValue = a => globalThis.__STATE__[a.key]
`)
const reactShim = dataModule(`
  const R = globalThis.__REACT__
  export const useCallback = R.useCallback, useEffect = R.useEffect, useRef = R.useRef, useState = R.useState, useMemo = R.useMemo
  export default R
`)
const jsxShim = dataModule(`
  const J = globalThis.__JSX__
  export const jsx = J.jsx, jsxs = J.jsxs, Fragment = J.Fragment
`)

async function loadPlugin() {
  const source = await readFile(new URL('./plugin.js', import.meta.url), 'utf8')
  const map = { '@hermes/plugin-sdk': sdk, react: reactShim, 'react/jsx-runtime': jsxShim }
  const out = source.replace(/from\s*(['"])([^'"]+)\1/g, (m, q, spec) => `from ${q}${map[spec] ?? spec}${q}`)
  return import(dataModule(out))
}

const flush = () => act(async () => { await new Promise(r => setTimeout(r, 0)) })

function setup(responder, state = { focusedSessionId: 'conv-1', focusedSessionProfile: 'example-profile' }) {
  globalThis.__STATE__ = state
  globalThis.__NOTES__ = []
  globalThis.__EVENTS__ = {}
  globalThis.__CALLS__ = []
  globalThis.__REQUEST__ = async (method, params) => {
    globalThis.__CALLS__.push([method, params])
    return responder(method, params)
  }
}

const STATE = {
  available: true, current: null, default: null, warnings: [],
  presets: [{ name: 'daily', description: 'Everyday chat' }, { name: 'coding', description: 'Terminal and files' }]
}

async function render(mod) {
  const el = document.createElement('div')
  document.body.appendChild(el)
  const root = createRoot(el)
  await act(async () => root.render(React.createElement(mod.PresetPicker)))
  await flush()
  return { el, root }
}

test('registers a composer action', async () => {
  const mod = await loadPlugin()
  const regs = []
  mod.default.register({ register: c => regs.push(c) })
  assert.equal(mod.default.id, 'hermes-token-router')
  assert.equal(regs[0].area, 'composer.actions')
})

test('shows the chat preset and switches it', async () => {
  const mod = await loadPlugin()
  setup((method, params) => {
    if (method.endsWith('preset.state')) return { ...STATE }
    if (method.endsWith('preset.set')) return { ...STATE, current: params.name, ok: true, message: `now ${params.name}` }
  })
  const { el, root } = await render(mod)
  assert.deepEqual(globalThis.__CALLS__[0], ['plugin.hermes-token-router.preset.state', { session_id: 'conv-1' }])
  assert.match(el.querySelector('[data-slot="tool-preset-pill"]').textContent, /Tools: all/)
  const rows = [...el.querySelectorAll('[data-preset]')].map(b => b.dataset.preset)
  assert.deepEqual(rows, ['daily', 'coding', 'off'])
  assert.equal(el.querySelector('[data-preset="off"]').getAttribute('aria-checked'), 'true')
  await act(async () => el.querySelector('[data-preset="daily"]').click())
  await flush()
  assert.deepEqual(globalThis.__CALLS__.at(-1), ['plugin.hermes-token-router.preset.set', { session_id: 'conv-1', name: 'daily' }])
  assert.match(el.querySelector('[data-slot="tool-preset-pill"]').textContent, /Tools: daily/)
  assert.equal(el.querySelector('[data-preset="daily"]').getAttribute('aria-checked'), 'true')
  assert.equal(globalThis.__NOTES__[0].message, 'now daily')
  await act(async () => root.unmount())
})

test('refreshes when the backend says the preset changed (slash command)', async () => {
  const mod = await loadPlugin()
  let current = null
  setup(method => (method.endsWith('preset.state') ? { ...STATE, current } : null))
  const { el, root } = await render(mod)
  current = 'coding'
  await act(async () => globalThis.__EVENTS__['plugin.hermes-token-router.preset.changed']())
  await flush()
  assert.match(el.querySelector('[data-slot="tool-preset-pill"]').textContent, /Tools: coding/)
  await act(async () => root.unmount())
})

test('hidden when the profile does not run the router', async () => {
  const mod = await loadPlugin()
  setup(() => { const e = new Error('Method not found'); e.code = -32601; throw e })
  const { el, root } = await render(mod)
  assert.equal(el.querySelector('[data-slot="tool-preset-pill"]'), null)
  await act(async () => root.unmount())
})

for (const name of ['coding', 'off']) {
  test(`new draft: ${name} targets only the fresh composer, never profile-wide state`, async () => {
    const mod = await loadPlugin()
    const sent = []
    globalThis.__SUBMIT__ = (...args) => { sent.push(args); return true }
    setup(() => ({ ...STATE, default: 'daily' }), { focusedSessionId: null, focusedSessionProfile: 'example-profile' })
    const { el, root } = await render(mod)
    assert.deepEqual(globalThis.__CALLS__[0], ['@example-profile'])
    assert.match(el.querySelector('[data-slot="tool-preset-pill"]').textContent, /Tools: daily/)
    await act(async () => el.querySelector(`[data-preset="${name}"]`).click())
    assert.deepEqual(sent, [['new', `/router preset ${name}`]])
    assert.equal(globalThis.__CALLS__.some(([m]) => m.endsWith('preset.set')), false)
    assert.equal(globalThis.__NOTES__.some(n => n.kind === 'success'), false)
    await act(async () => root.unmount())
  })
}

test('unavailable draft: show the manual command and do not queue a choice', async () => {
  const mod = await loadPlugin()
  globalThis.__SUBMIT__ = () => false
  setup(() => STATE, { focusedSessionId: null, focusedSessionProfile: 'example-profile' })
  const { el, root } = await render(mod)
  await act(async () => el.querySelector('[data-preset="off"]').click())
  assert.ok(el.textContent.includes('/router preset off'))
  assert.equal(globalThis.__CALLS__.some(([m]) => m.endsWith('preset.set')), false)
  await act(async () => root.unmount())
})

test('a refused change keeps the popover and shows the reason', async () => {
  const mod = await loadPlugin()
  setup((method, params) =>
    method.endsWith('preset.state') ? { ...STATE } : { ...STATE, ok: false, message: `No preset named '${params.name}'.` }
  )
  const { el, root } = await render(mod)
  await act(async () => el.querySelector('[data-preset="coding"]').click())
  await flush()
  assert.match(el.textContent, /No preset named 'coding'/)
  assert.equal(globalThis.__NOTES__.length, 0)
  await act(async () => root.unmount())
})

test('pure helpers', async () => {
  const mod = await loadPlugin()
  assert.equal(mod.pillLabel(null, 'x'), 'Tools')
  assert.equal(mod.pillLabel({ current: 'daily' }, 'x'), 'Tools: daily')
  assert.equal(mod.isUnavailable({ code: -32601 }), true)
  assert.equal(mod.isUnavailable(new Error('permission_denied')), false)
})


const CATALOG = {
  available: true, source: 'config', default_preset: null, warnings: [],
  always_include: ['memory'],
  presets: [
    { name: 'daily', description: 'Everyday chat', toolsets: ['web'], tools: [], exclude_tools: [] },
    { name: 'coding', description: 'Terminal and files', toolsets: ['terminal'], tools: [], exclude_tools: [] }
  ],
  toolsets: [
    { name: 'memory', description: 'Memory', tools: ['memory'] },
    { name: 'terminal', description: 'Shell', tools: ['terminal', 'process_manage'] },
    { name: 'web', description: 'Web search', tools: ['web_search', 'web_extract'] }
  ]
}

function typeInto(input, value) {
  const setter = Object.getOwnPropertyDescriptor(dom.window.HTMLInputElement.prototype, 'value').set
  setter.call(input, value)
  input.dispatchEvent(new dom.window.Event('input', { bubbles: true }))
}

async function openEditor(responder) {
  const mod = await loadPlugin()
  setup(responder)
  const view = await render(mod)
  await act(async () => view.el.querySelector('[data-action="edit-presets"]').click())
  await flush()
  return view
}

test('editor: loads presets and toolsets, edits, renames, adds and saves', async () => {
  let saved = null
  const { el, root } = await openEditor((method, params) => {
    if (method.endsWith('preset.state')) return { ...STATE }
    if (method.endsWith('preset.catalog')) return CATALOG
    if (method.endsWith('preset.save')) { saved = params; return { ...CATALOG, ok: true } }
  })
  assert.ok(el.querySelector('[data-dialog]'))
  assert.deepEqual([...el.querySelectorAll('[data-draft]')].map(b => b.dataset.draft), ['daily', 'coding'])
  const memory = el.querySelector('[data-toolset="memory"] input')
  assert.ok(memory.checked && memory.disabled) // always included
  assert.equal(el.querySelector('[data-toolset="web"] input').checked, true)
  // rename daily -> chat, add terminal, make it the default
  await act(async () => typeInto(el.querySelector('[data-field="name"]'), 'Chat'))
  await act(async () => el.querySelector('[data-toolset="terminal"] input').click())
  await act(async () => el.querySelector('input[data-field="default"]').click())
  // add a new preset with web only
  await act(async () => el.querySelector('[data-action="add-preset"]').click())
  await act(async () => typeInto(el.querySelector('[data-field="name"]'), 'reading'))
  await act(async () => el.querySelector('[data-toolset="web"] input').click())
  await act(async () => el.querySelector('[data-action="save"]').click())
  await flush()
  assert.deepEqual(saved.presets.map(p => [p.name, p.toolsets]), [['chat', ['web', 'terminal']], ['coding', ['terminal']], ['reading', ['web']]])
  assert.equal(saved.default_preset, 'chat')
  assert.deepEqual(saved.renames, { daily: 'chat' })
  assert.equal(saved.session_id, 'conv-1')
  assert.equal(el.querySelector('[data-dialog]'), null) // closed after saving
  assert.equal(globalThis.__NOTES__.at(-1).message, 'Tool presets saved.')
  await act(async () => root.unmount())
})

test('editor: blocks bad names and empty presets before saving', async () => {
  let calls = 0
  const { el, root } = await openEditor(method => {
    if (method.endsWith('preset.state')) return { ...STATE }
    if (method.endsWith('preset.catalog')) return CATALOG
    if (method.endsWith('preset.save')) { calls++; return { ok: true } }
  })
  await act(async () => el.querySelector('[data-action="add-preset"]').click())
  await act(async () => typeInto(el.querySelector('[data-field="name"]'), 'coding'))
  await act(async () => el.querySelector('[data-action="save"]').click())
  await flush()
  const text = el.querySelector('[data-slot="editor-errors"]').textContent
  assert.match(text, /"coding" is used twice/)
  assert.match(text, /tick at least one toolset/)
  assert.equal(calls, 0)
  await act(async () => root.unmount())
})

test('editor: shows backend errors and stays open; delete removes a preset', async () => {
  let saved = null
  const { el, root } = await openEditor((method, params) => {
    if (method.endsWith('preset.state')) return { ...STATE }
    if (method.endsWith('preset.catalog')) return { ...CATALOG, source: 'editor' }
    if (method.endsWith('preset.save')) { saved = params; return { ok: false, errors: ["'coding': unknown toolset(s) gone"] } }
  })
  assert.ok(el.querySelector('[data-action="reset"]')) // "Use config.yaml" only when editor presets exist
  await act(async () => el.querySelector('[data-action="delete-preset"]').click())
  assert.deepEqual([...el.querySelectorAll('[data-draft]')].map(b => b.dataset.draft), ['coding'])
  await act(async () => el.querySelector('[data-action="save"]').click())
  await flush()
  assert.deepEqual(saved.presets.map(p => p.name), ['coding'])
  assert.match(el.querySelector('[data-slot="editor-errors"]').textContent, /unknown toolset/)
  assert.ok(el.querySelector('[data-dialog]'))
  await act(async () => root.unmount())
})

test('editor helpers', async () => {
  const mod = await loadPlugin()
  assert.equal(mod.uniqueName([{ name: 'preset' }, { name: 'preset-2' }]), 'preset-3')
  assert.deepEqual(mod.draftProblems([{ name: 'off', toolsets: ['web'], tools: [] }]).length, 1)
})


test('comes back after a failed first load (router reloading)', async () => {
  const mod = await loadPlugin()
  let fail = true
  setup(method => {
    if (fail) { const e = new Error('Method not found'); e.code = -32601; throw e }
    return { ...STATE, current: 'daily' }
  })
  const { el, root } = await render(mod)
  assert.equal(el.querySelector('[data-slot="tool-preset-pill"]'), null)
  fail = false
  await act(async () => window.dispatchEvent(new window.Event('focus')))
  await flush()
  assert.match(el.querySelector('[data-slot="tool-preset-pill"]').textContent, /Tools: daily/)
  await act(async () => root.unmount())
})

test('loads on an older host without dialog/checkbox exports', async () => {
  const source = await readFile(new URL('./plugin.js', import.meta.url), 'utf8')
  const thin = dataModule(`
    const R = globalThis.__REACT__
    export const COMPOSER_AREAS = { actions: 'composer.actions' }
    export const Popover = ({ children }) => R.createElement('div', null, children)
    export const PopoverTrigger = ({ children }) => children
    export const PopoverContent = ({ children }) => R.createElement('div', null, children)
    const atom = key => ({ key, get: () => globalThis.__STATE__[key] })
    export const host = { state: { focusedSessionId: atom('focusedSessionId'), focusedSessionProfile: atom('focusedSessionProfile') },
      request: (m, p) => globalThis.__REQUEST__(m, p), notify: () => {} }
    export const useValue = a => globalThis.__STATE__[a.key]
  `)
  const map = { '@hermes/plugin-sdk': thin, react: reactShim, 'react/jsx-runtime': jsxShim }
  const mod = await import(dataModule(source.replace(/from\s*(['"])([^'"]+)\1/g, (m, q, spec) => `from ${q}${map[spec] ?? spec}${q}`)))
  assert.equal(mod.HAS_EDITOR, false)
  setup(() => ({ ...STATE }))
  const { el, root } = await render(mod)
  assert.match(el.querySelector('[data-slot="tool-preset-pill"]').textContent, /Tools: all/)
  assert.equal(el.querySelector('[data-action="edit-presets"]'), null)
  await act(async () => root.unmount())
})


test('pin a preset as the profile default from the button', async () => {
  const mod = await loadPlugin()
  let def = null
  setup((method, params) => {
    if (method.endsWith('preset.state')) return { ...STATE, default: def }
    if (method.endsWith('preset.default')) {
      def = params.name === 'off' ? null : params.name
      return { ok: true, default: def, message: `New chats start on '${def}'.` }
    }
  })
  const { el, root } = await render(mod)
  assert.equal(el.querySelector('[data-default="off"]').getAttribute('aria-pressed'), 'true')
  await act(async () => el.querySelector('[data-default="daily"]').click())
  await flush()
  assert.deepEqual(globalThis.__CALLS__.find(c => c[0].endsWith('preset.default')), ['plugin.hermes-token-router.preset.default', { name: 'daily' }])
  assert.equal(el.querySelector('[data-default="daily"]').getAttribute('aria-pressed'), 'true')
  assert.match(el.querySelector('[data-preset="daily"]').textContent, /default/)
  assert.match(globalThis.__NOTES__.at(-1).message, /daily/)
  // the open chat itself is unchanged
  assert.match(el.querySelector('[data-slot="tool-preset-pill"]').textContent, /Tools: all/)
  await act(async () => root.unmount())
})
