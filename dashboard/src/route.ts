import { useSyncExternalStore } from 'react'

export type Route = { screen: string; query: URLSearchParams }

export function parse(hash: string): Route {
  const [screen = '', query = ''] = hash.replace(/^#\/?/, '').split('?')
  return { screen, query: new URLSearchParams(query) }
}

export const link = (screen: string, query: Record<string, string | number | undefined> = {}) => {
  const q = new URLSearchParams(Object.entries(query).flatMap(([k, v]) => (v === undefined ? [] : [[k, String(v)]]))).toString()
  return `#/${screen}${q ? `?${q}` : ''}`
}

/** `replace` keeps the back button useful while someone steps through frames. */
export function go(hash: string, replace = false) {
  if (replace) {
    history.replaceState(null, '', hash)
    window.dispatchEvent(new HashChangeEvent('hashchange'))
  } else window.location.hash = hash
}

const subscribe = (changed: () => void) => {
  window.addEventListener('hashchange', changed)
  return () => window.removeEventListener('hashchange', changed)
}

export const useRoute = () => parse(useSyncExternalStore(subscribe, () => window.location.hash))
