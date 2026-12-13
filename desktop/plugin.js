// Hermes Tool Router: tool preset picker in the chat composer.
// Shows the focused chat's tool preset and lets you switch it (or turn it off).
// Talks to the agent half through plugin RPC: plugin.hermes-token-router.preset.state / preset.set.
// Renders nothing when the focused profile does not run the router (method not found).
// Namespace import: a host build that lacks one of the optional UI pieces below still
// loads the plugin (named imports would fail the whole module), and plain elements stand in.
import * as SDK from '@hermes/plugin-sdk'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { jsx, jsxs } from 'react/jsx-runtime'

const { COMPOSER_AREAS, host, useValue } = SDK
const cn = SDK.cn || ((...values) => values.filter(Boolean).join(' '))
const haptic = SDK.haptic || (() => {})
const Codicon = SDK.Codicon || (() => null)
const Separator = SDK.Separator || (({ className }) => jsx('hr', { className }))
const Popover = SDK.Popover
const PopoverTrigger = SDK.PopoverTrigger
const PopoverContent = SDK.PopoverContent
const Button = SDK.Button || (({ variant, size, ...props }) => jsx('button', { type: 'button', ...props }))
const Input = SDK.Input || (props => jsx('input', props))
const Checkbox =
  SDK.Checkbox ||
  (({ checked, onCheckedChange, ...props }) =>
    jsx('input', { type: 'checkbox', checked: !!checked, onChange: e => onCheckedChange?.(e.target.checked), ...props }))
const Dialog = SDK.Dialog
const DialogContent = SDK.DialogContent
const DialogHeader = SDK.DialogHeader || (({ children }) => jsx('div', { children }))
const DialogTitle = SDK.DialogTitle || (({ children }) => jsx('div', { className: 'text-sm font-medium', children }))
const DialogDescription = SDK.DialogDescription || (({ children }) => jsx('div', { className: 'text-xs', children }))
const DialogFooter = SDK.DialogFooter || (({ children }) => jsx('div', { className: 'flex justify-end gap-2', children }))
export const HAS_EDITOR = Boolean(Dialog && DialogContent)
export const RETRY_MS = 15000

export const PLUGIN_ID = 'hermes-token-router'
export const RPC_PREFIX = `plugin.${PLUGIN_ID}.`
export const CHANGED_EVENT = `${RPC_PREFIX}preset.changed`
export const OFF = 'off'

export function errorText(error) {
  if (!error) return ''
  if (typeof error === 'string') return error
  return String(error.message || error.reason || error.code || error)
}

/** The router is not loaded for this profile (or an older router without the picker). */
export function isUnavailable(error) {
  const text = errorText(error).toLowerCase()
  const code = error && typeof error === 'object' ? error.code : undefined
  return code === -32601 || text.includes('-32601') || text.includes('method not found') || text.includes('unknown method')
}

/** The profile the focused chat (or the new-chat tab) belongs to. */
export function focusedProfile() {
  return host.state.focusedSessionProfile?.get?.() || host.state.profile?.get?.() || null
}

/** RPC to the router of the focused chat's profile. A call naming a session is routed by the
 *  session; a new chat has none, so it goes to that profile's backend explicitly (the plain
 *  request would reach the app's launch profile, which may not run the router). */
export function routerRequest(method, params) {
  const profile = focusedProfile()
  if (!params?.session_id && profile && typeof host.requestProfile === 'function') {
    return host.requestProfile(profile, method, params || {})
  }
  return host.request(method, params || {})
}

export async function loadPresetState(request, sessionId) {
  return request(`${RPC_PREFIX}preset.state`, sessionId ? { session_id: sessionId } : {})
}

export async function choosePreset(request, sessionId, name) {
  return request(`${RPC_PREFIX}preset.set`, { session_id: sessionId, name })
}

export function pillLabel(state, sessionId) {
  if (!state) return 'Tools'
  const current = sessionId ? state.current : state.default
  return current ? `Tools: ${current}` : 'Tools: all'
}

export function rowsFor(state) {
  const presets = Array.isArray(state?.presets) ? state.presets : []
  return [
    ...presets.map(preset => ({ name: preset.name, label: preset.name, description: preset.description || '' })),
    { name: OFF, label: 'All tools', description: 'No preset: the full tool list' }
  ]
}

export function isCurrent(state, sessionId, name) {
  const current = (sessionId ? state?.current : state?.default) || null
  return name === OFF ? current === null : current === name
}

export async function loadCatalog(request, sessionId) {
  return request(`${RPC_PREFIX}preset.catalog`, sessionId ? { session_id: sessionId } : {})
}

export async function savePresets(request, sessionId, payload) {
  return request(`${RPC_PREFIX}preset.save`, { ...(sessionId ? { session_id: sessionId } : {}), ...payload })
}

export async function resetPresets(request, sessionId) {
  return request(`${RPC_PREFIX}preset.reset`, sessionId ? { session_id: sessionId } : {})
}

export const NAME_RE = /^[a-z0-9][a-z0-9_-]{0,31}$/

let draftSeq = 0
export function draftsFrom(catalog) {
  return (catalog?.presets || []).map(preset => ({
    key: `d${++draftSeq}`,
    origName: preset.name,
    name: preset.name,
    description: preset.description || '',
    toolsets: [...(preset.toolsets || [])],
    tools: [...(preset.tools || [])],
    exclude_tools: [...(preset.exclude_tools || [])]
  }))
}

export function uniqueName(drafts, base = 'preset') {
  const taken = new Set(drafts.map(d => d.name))
  if (!taken.has(base)) return base
  for (let i = 2; ; i++) if (!taken.has(`${base}-${i}`)) return `${base}-${i}`
}

/** Problems to fix before saving (the backend checks again). */
export function draftProblems(drafts) {
  const problems = []
  const seen = new Set()
  for (const d of drafts) {
    const name = d.name.trim().toLowerCase()
    if ([OFF, 'clear', 'none', 'list', 'status'].includes(name)) problems.push(`"${name}" is a reserved command`)
    else if (!NAME_RE.test(name)) problems.push(`"${d.name || '(empty)'}": use a-z, 0-9, - or _ (up to 32)`)
    else if (seen.has(name)) problems.push(`"${name}" is used twice`)
    seen.add(name)
    if (!d.toolsets.length && !d.tools.length) problems.push(`"${name || '(empty)'}": tick at least one toolset`)
  }
  return problems
}

export function buildSavePayload(drafts, defaultKey) {
  const renames = {}
  const presets = drafts.map(d => {
    const name = d.name.trim().toLowerCase()
    if (d.origName && d.origName !== name) renames[d.origName] = name
    return { name, description: d.description.trim(), toolsets: d.toolsets, tools: d.tools, exclude_tools: d.exclude_tools }
  })
  const def = drafts.find(d => d.key === defaultKey)
  return { presets, default_preset: def ? def.name.trim().toLowerCase() : null, renames }
}

export function PresetEditor({ open, onOpenChange, sessionId, onSaved }) {
  const [catalog, setCatalog] = useState(null)
  const [drafts, setDrafts] = useState([])
  const [selected, setSelected] = useState(null)
  const [defaultKey, setDefaultKey] = useState(null)
  const [busy, setBusy] = useState(false)
  const [errors, setErrors] = useState([])

  const adopt = useCallback(next => {
    const fresh = draftsFrom(next)
    setCatalog(next)
    setDrafts(fresh)
    setSelected(fresh[0]?.key || null)
    setDefaultKey(fresh.find(d => d.name === next?.default_preset)?.key || null)
  }, [])

  useEffect(() => {
    if (!open) return
    setErrors([])
    loadCatalog(routerRequest, sessionId)
      .then(adopt)
      .catch(cause => setErrors([errorText(cause)]))
  }, [open, sessionId, adopt])

  const current = drafts.find(d => d.key === selected) || null
  const always = useMemo(() => new Set(catalog?.always_include || []), [catalog])
  const problems = useMemo(() => draftProblems(drafts), [drafts])

  const update = (key, patch) => setDrafts(list => list.map(d => (d.key === key ? { ...d, ...patch } : d)))
  const toggleToolset = (name, on) => {
    if (!current) return
    const next = on ? [...new Set([...current.toolsets, name])] : current.toolsets.filter(t => t !== name)
    update(current.key, { toolsets: next })
  }
  const addPreset = () => {
    const draft = { key: `d${++draftSeq}`, origName: null, name: uniqueName(drafts), description: '', toolsets: [], tools: [], exclude_tools: [] }
    setDrafts(list => [...list, draft])
    setSelected(draft.key)
  }
  const removePreset = key => {
    setDrafts(list => {
      const next = list.filter(d => d.key !== key)
      if (selected === key) setSelected(next[0]?.key || null)
      return next
    })
    if (defaultKey === key) setDefaultKey(null)
  }

  const save = async () => {
    if (problems.length) {
      setErrors(problems)
      return
    }
    setBusy(true)
    setErrors([])
    try {
      const result = await savePresets(routerRequest, sessionId, buildSavePayload(drafts, defaultKey))
      if (!result || result.ok === false) {
        setErrors(result?.errors?.length ? result.errors : ['Could not save the presets.'])
        return
      }
      host.notify({ kind: 'success', message: 'Tool presets saved.' })
      onSaved?.(result)
      onOpenChange(false)
    } catch (cause) {
      setErrors([errorText(cause)])
    } finally {
      setBusy(false)
    }
  }

  const reset = async () => {
    setBusy(true)
    try {
      const result = await resetPresets(routerRequest, sessionId)
      adopt(result)
      onSaved?.(result)
      host.notify({ kind: 'success', message: 'Using the presets from config.yaml again.' })
    } catch (cause) {
      setErrors([errorText(cause)])
    } finally {
      setBusy(false)
    }
  }

  const toolsets = catalog?.toolsets || []
  const extras = current ? current.tools.length + current.exclude_tools.length : 0

  return jsx(Dialog, {
    open,
    onOpenChange,
    children: jsxs(DialogContent, {
      className: 'w-[44rem] max-w-[calc(100vw-2rem)]',
      'data-slot': 'tool-preset-editor',
      children: [
        jsxs(DialogHeader, {
          children: [
            jsx(DialogTitle, { children: 'Tool presets' }),
            jsx(DialogDescription, {
              children:
                'Each preset is a set of tools a chat may use. Pick one per chat from the Tools button. Saved for this profile; changes apply from the next message.'
            })
          ]
        }),
        jsxs('div', {
          className: 'grid min-h-[22rem] grid-cols-[11rem_1fr] gap-3',
          children: [
            jsxs('div', {
              className: 'flex flex-col gap-1 border-r border-(--ui-border) pr-3',
              children: [
                ...drafts.map(d =>
                  jsxs(
                    'button',
                    {
                      type: 'button',
                      'data-draft': d.name,
                      onClick: () => setSelected(d.key),
                      className: cn(
                        'flex items-center justify-between rounded-md px-2 py-1.5 text-left text-xs',
                        d.key === selected ? 'bg-(--chrome-action-hover) font-medium' : 'hover:bg-(--chrome-action-hover)'
                      ),
                      children: [
                        jsx('span', { className: 'truncate', children: d.name || '(no name)' }),
                        d.key === defaultKey
                          ? jsx('span', { className: 'text-[0.625rem] text-(--ui-text-tertiary)', children: 'default' })
                          : null
                      ]
                    },
                    d.key
                  )
                ),
                jsxs('button', {
                  type: 'button',
                  'data-action': 'add-preset',
                  onClick: addPreset,
                  className: 'mt-1 flex items-center gap-1 rounded-md px-2 py-1.5 text-xs text-(--ui-text-tertiary) hover:bg-(--chrome-action-hover)',
                  children: [jsx(Codicon, { name: 'add', size: '0.875rem' }), 'New preset']
                })
              ]
            }),
            current
              ? jsxs('div', {
                  className: 'flex min-w-0 flex-col gap-2',
                  children: [
                    jsxs('div', {
                      className: 'grid grid-cols-[5.5rem_1fr] items-center gap-2 text-xs',
                      children: [
                        jsx('span', { children: 'Name' }),
                        jsx(Input, {
                          'aria-label': 'Preset name',
                          'data-field': 'name',
                          value: current.name,
                          onChange: e => update(current.key, { name: e.target.value.toLowerCase() })
                        }),
                        jsx('span', { children: 'Description' }),
                        jsx(Input, {
                          'aria-label': 'Preset description',
                          'data-field': 'description',
                          value: current.description,
                          onChange: e => update(current.key, { description: e.target.value })
                        })
                      ]
                    }),
                    jsxs('label', {
                      className: 'flex items-center gap-2 text-xs',
                      children: [
                        jsx(Checkbox, {
                          'data-field': 'default',
                          checked: defaultKey === current.key,
                          onCheckedChange: on => setDefaultKey(on ? current.key : null)
                        }),
                        'Start new chats on this preset'
                      ]
                    }),
                    jsx('div', { className: 'mt-1 text-xs font-medium', children: 'Tools in this preset' }),
                    jsx('div', {
                      className: 'flex max-h-64 flex-col gap-0.5 overflow-y-auto pr-1',
                      children: toolsets.map(ts => {
                        const fixed = always.has(ts.name)
                        return jsxs(
                          'label',
                          {
                            'data-toolset': ts.name,
                            className: 'flex items-start gap-2 rounded-md px-1 py-1 text-xs hover:bg-(--chrome-action-hover)',
                            title: ts.tools.join(', '),
                            children: [
                              jsx(Checkbox, {
                                className: 'mt-0.5',
                                checked: fixed || current.toolsets.includes(ts.name),
                                disabled: fixed,
                                onCheckedChange: on => toggleToolset(ts.name, on === true)
                              }),
                              jsxs('span', {
                                className: 'min-w-0 flex-1',
                                children: [
                                  jsxs('span', {
                                    className: 'font-medium',
                                    children: [ts.name, jsx('span', {
                                      className: 'ml-1 font-normal text-(--ui-text-quaternary)',
                                      children: fixed ? '(always included)' : `${ts.tools.length} tool${ts.tools.length === 1 ? '' : 's'}`
                                    })]
                                  }),
                                  jsx('span', {
                                    className: 'block truncate text-(--ui-text-tertiary)',
                                    children: ts.description || ts.tools.join(', ')
                                  })
                                ]
                              })
                            ]
                          },
                          ts.name
                        )
                      })
                    }),
                    extras
                      ? jsx('div', {
                          className: 'text-[0.6875rem] text-(--ui-text-quaternary)',
                          children: `Also keeps ${extras} single-tool setting(s) from config.yaml (tools / exclude_tools).`
                        })
                      : null,
                    jsx('div', {
                      children: jsx(Button, {
                        size: 'sm',
                        variant: 'ghost',
                        'data-action': 'delete-preset',
                        onClick: () => removePreset(current.key),
                        children: 'Delete preset'
                      })
                    })
                  ]
                })
              : jsx('div', {
                  className: 'self-center text-xs text-(--ui-text-tertiary)',
                  children: catalog ? 'No presets yet. Add one with New preset.' : 'Loading...'
                })
          ]
        }),
        errors.length
          ? jsx('div', {
              'data-slot': 'editor-errors',
              className: 'text-xs text-destructive',
              children: errors.map(e => jsx('div', { children: e }, e))
            })
          : null,
        jsxs(DialogFooter, {
          children: [
            catalog?.source === 'editor'
              ? jsx(Button, {
                  variant: 'ghost',
                  size: 'sm',
                  disabled: busy,
                  'data-action': 'reset',
                  title: 'Forget the presets saved here and use the router config.yaml again',
                  onClick: () => void reset(),
                  children: 'Use config.yaml'
                })
              : null,
            jsx(Button, { variant: 'ghost', size: 'sm', onClick: () => onOpenChange(false), children: 'Cancel' }),
            jsx(Button, {
              size: 'sm',
              disabled: busy || !catalog,
              'data-action': 'save',
              onClick: () => void save(),
              children: busy ? 'Saving' : 'Save'
            })
          ]
        })
      ]
    })
  })
}

export async function setDefaultPreset(request, name) {
  return request(`${RPC_PREFIX}preset.default`, { name })
}

export function isDefault(state, name) {
  const def = state?.default || null
  return name === OFF ? def === null : def === name
}

function PresetRow({ row, selected, isDefaultRow, disabled, onPick, onDefault, profile }) {
  return jsxs('div', {
    className: 'flex items-stretch gap-0.5',
    children: [
      jsxs('button', {
        type: 'button',
        role: 'menuitemradio',
        'aria-checked': selected,
        'data-preset': row.name,
        disabled,
        onClick: () => onPick(row.name),
        className: cn(
          'flex min-w-0 flex-1 items-start gap-2 rounded-md px-2 py-1.5 text-left text-xs transition-colors',
          'hover:bg-(--chrome-action-hover) disabled:cursor-not-allowed disabled:opacity-50'
        ),
        children: [
          jsx(Codicon, {
            name: selected ? 'check' : 'blank',
            size: '0.875rem',
            className: selected ? 'mt-0.5 text-(--ui-accent)' : 'mt-0.5 opacity-0'
          }),
          jsxs('span', {
            className: 'min-w-0 flex-1',
            children: [
              jsxs('span', {
                className: 'block font-medium',
                children: [
                  row.label,
                  isDefaultRow
                    ? jsx('span', { className: 'ml-1.5 font-normal text-(--ui-text-quaternary)', children: 'default' })
                    : null
                ]
              }),
              row.description
                ? jsx('span', { className: 'block truncate text-(--ui-text-tertiary)', children: row.description })
                : null
            ]
          })
        ]
      }),
      jsx('button', {
        type: 'button',
        'data-default': row.name,
        'aria-pressed': isDefaultRow,
        disabled,
        title: isDefaultRow
          ? `New ${profile || ''} chats start on this`.replace('  ', ' ')
          : `Start new ${profile || ''} chats on this`.replace('  ', ' '),
        'aria-label': isDefaultRow ? `${row.label} is the default for new chats` : `Make ${row.label} the default for new chats`,
        onClick: () => onDefault(row.name),
        className: cn(
          'flex w-7 shrink-0 items-center justify-center rounded-md transition-colors hover:bg-(--chrome-action-hover)',
          'disabled:cursor-not-allowed disabled:opacity-50',
          isDefaultRow ? 'text-(--ui-accent)' : 'text-(--ui-text-quaternary)'
        ),
        children: jsx(Codicon, { name: isDefaultRow ? 'pinned' : 'pin', size: '0.875rem' })
      })
    ]
  })
}

export function PresetPicker() {
  const sessionId = useValue(host.state.focusedSessionId)
  const profile = useValue(host.state.focusedSessionProfile)
  const [state, setState] = useState(null)
  const [hidden, setHidden] = useState(true) // shown once the router answers for this profile
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [open, setOpen] = useState(false)
  const [editing, setEditing] = useState(false)
  const generation = useRef(0)

  const retry = useRef(null)
  const refresh = useCallback(async () => {
    const mine = ++generation.current
    if (retry.current) {
      clearTimeout(retry.current)
      retry.current = null
    }
    try {
      const next = await loadPresetState(routerRequest, host.state.focusedSessionId.get())
      if (mine !== generation.current) return
      setHidden(!next || next.available === false)
      setState(next)
      setError('')
    } catch (cause) {
      if (mine !== generation.current) return
      if (isUnavailable(cause)) {
        setHidden(true)
        setState(null)
      } else {
        setError(errorText(cause)) // keeps the last known state
      }
      // The router may be reloading (plugin update) or the backend reconnecting: try again.
      retry.current = setTimeout(() => void refresh(), RETRY_MS)
    }
  }, [])

  useEffect(() => {
    void refresh()
  }, [sessionId, profile, refresh])

  useEffect(() => {
    const onFocus = () => void refresh()
    window.addEventListener('focus', onFocus)
    return () => {
      window.removeEventListener('focus', onFocus)
      if (retry.current) clearTimeout(retry.current)
    }
  }, [refresh])

  useEffect(() => {
    if (typeof host.onEvent !== 'function') return undefined
    return host.onEvent(CHANGED_EVENT, () => void refresh())
  }, [refresh])

  const pick = useCallback(
    async name => {
      const current = host.state.focusedSessionId.get() || null
      if (current !== (sessionId || null) || host.state.focusedSessionProfile.get() !== profile) return
      if (!current) {
        // A slash command creates its own session before dispatch. The SDK's
        // 'new' target refuses a stale draft; never fall back to a profile RPC.
        if (!NAME_RE.test(name)) return
        const command = `/router preset ${name}`
        if (!host.composer?.submit?.('new', command)) {
          setError(`No draft available. Send ${command} in the intended chat.`)
          return
        }
        // Submission is not confirmation. The session change/event refreshes the pill.
        setError('')
        setOpen(false)
        return
      }
      setBusy(true)
      setError('')
      haptic('tap')
      try {
        const result = await choosePreset(routerRequest, current, name)
        if (host.state.focusedSessionId.get() !== current || host.state.focusedSessionProfile.get() !== profile) return
        setState(result)
        if (result && result.ok === false) {
          setError(result.message || 'Could not change the tool preset.')
        } else {
          setOpen(false)
          host.notify({ kind: 'success', message: result?.message || 'Tool preset changed.' })
        }
      } catch (cause) {
        setError(errorText(cause))
      } finally {
        setBusy(false)
      }
    },
    [sessionId, profile]
  )

  const makeDefault = useCallback(async name => {
    setBusy(true)
    setError('')
    haptic('tap')
    try {
      const result = await setDefaultPreset(routerRequest, name)
      if (!result || result.ok === false) {
        setError((result?.errors || [result?.message]).filter(Boolean).join(' ') || 'Could not change the default.')
      } else {
        host.notify({ kind: 'success', message: result.message || 'Default preset changed.' })
        await refresh()
      }
    } catch (cause) {
      setError(errorText(cause))
    } finally {
      setBusy(false)
    }
  }, [refresh])

  if (hidden) return null

  const rows = rowsFor(state)
  const noSession = !sessionId
  const hasPresets = rows.length > 1

  return jsxs(Popover, {
    open,
    onOpenChange: next => {
      setOpen(next)
      if (next) void refresh()
    },
    children: [
      jsx(PopoverTrigger, {
        asChild: true,
        children: jsxs('button', {
          type: 'button',
          'aria-label': 'Choose the tool preset for this chat',
          'data-slot': 'tool-preset-pill',
          className: cn(
            'inline-flex h-7 max-w-40 items-center gap-1 rounded-md px-1.5 text-[0.6875rem] transition-colors',
            'text-(--ui-text-tertiary) hover:bg-(--chrome-action-hover) hover:text-foreground'
          ),
          children: [
            jsx(Codicon, { name: 'tools', size: '0.875rem' }),
            jsx('span', { className: 'truncate', children: pillLabel(state, sessionId) })
          ]
        })
      }),
      jsxs(PopoverContent, {
        align: 'end',
        sideOffset: 7,
        className: 'w-72 max-w-[calc(100vw-1rem)] p-2',
        children: [
          jsx('div', { className: 'px-2 pt-1 text-sm font-medium', children: 'Tool preset' }),
          jsx('div', {
            className: 'px-2 pb-2 text-[0.6875rem] text-(--ui-text-tertiary)',
            children: noSession
              ? 'Pick to run /router preset in this new chat before your first prompt. Pin to change the profile default.'
              : 'Only these tools are sent to the model, from your next message. Pin one to start every new chat on it.'
          }),
          jsx(Separator, { className: 'mb-1' }),
          hasPresets
            ? jsx('div', {
                role: 'menu',
                className: 'flex flex-col',
                children: rows.map(row =>
                  jsx(
                    PresetRow,
                    {
                      row,
                      selected: isCurrent(state, sessionId, row.name),
                      isDefaultRow: isDefault(state, row.name),
                      disabled: busy,
                      profile,
                      onPick: name => void pick(name),
                      onDefault: name => void makeDefault(name)
                    },
                    row.name
                  )
                )
              })
            : jsx('div', {
                className: 'px-2 py-1.5 text-xs text-(--ui-text-tertiary)',
                children: 'No presets defined. Add them under presets: in the router config.yaml.'
              }),
          error ? jsx('div', { className: 'px-2 pt-1 text-xs text-destructive', children: error }) : null,
          Array.isArray(state?.warnings) && state.warnings.length
            ? jsx('div', {
                className: 'px-2 pt-1 text-[0.6875rem] text-(--ui-text-quaternary)',
                children: `Config: ${state.warnings.join('; ')}`
              })
            : null,
          HAS_EDITOR ? jsx(Separator, { className: 'my-1' }) : null,
          !HAS_EDITOR ? null : jsxs('button', {
            type: 'button',
            'data-action': 'edit-presets',
            onClick: () => {
              setOpen(false)
              setEditing(true)
            },
            className: 'flex w-full items-center gap-2 rounded-md px-2 py-1.5 text-left text-xs hover:bg-(--chrome-action-hover)',
            children: [jsx(Codicon, { name: 'edit', size: '0.875rem' }), 'Edit presets...']
          })
        ]
      }),
      !HAS_EDITOR ? null : jsx(PresetEditor, {
        open: editing,
        onOpenChange: setEditing,
        sessionId,
        onSaved: () => void refresh()
      })
    ]
  })
}

export default {
  id: PLUGIN_ID,
  name: 'Tool Router presets',
  defaultEnabled: true,
  register(ctx) {
    ctx.register({
      id: 'preset-picker',
      area: COMPOSER_AREAS.actions,
      order: 40,
      render: () => jsx(PresetPicker, {})
    })
  }
}
