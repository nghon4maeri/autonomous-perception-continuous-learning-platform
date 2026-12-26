import { cleanup } from '@testing-library/react'
import { afterEach, beforeEach, vi } from 'vitest'
import { setLanguage } from './i18n'

// jsdom has no layout and no media queries; every one matches, so the page also believes that less motion is wanted
window.matchMedia = (media) => Object.assign(new EventTarget(), { matches: true, media, onchange: null, addListener: () => undefined, removeListener: () => undefined }) as MediaQueryList
window.ResizeObserver = class { observe() {} unobserve() {} disconnect() {} }

beforeEach(() => setLanguage('vi'))
afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  window.location.hash = ''
})
