import { Database, Gauge, Images, Route as RouteIcon, ScanEye } from 'lucide-react'
import { useEffect } from 'react'
import { setLanguage, t, useLanguage, type Language } from './i18n'
import { Choice } from './parts/basics'
import { link, useRoute } from './route'
import { DataScreen } from './screens/DataScreen'
import { FramesScreen } from './screens/FramesScreen'
import { GateScreen } from './screens/GateScreen'
import { LoopScreen } from './screens/LoopScreen'
import { PicturesScreen } from './screens/PicturesScreen'

const SCREENS = [
  { id: '', key: 'loop', icon: RouteIcon, screen: LoopScreen },
  { id: 'frames', key: 'frames', icon: ScanEye, screen: FramesScreen },
  { id: 'gate', key: 'gate', icon: Gauge, screen: GateScreen },
  { id: 'pictures', key: 'pictures', icon: Images, screen: PicturesScreen },
  { id: 'data', key: 'data', icon: Database, screen: DataScreen },
] as const

export default function App() {
  const language = useLanguage()
  const { screen, query } = useRoute()
  const current = SCREENS.find((s) => s.id === screen) ?? SCREENS[0]
  const name = t().nav[current.key]
  useEffect(() => { document.title = `${name} · APCL` }, [name])
  return (
    <div className="lg:grid lg:min-h-dvh lg:grid-cols-[88px_minmax(0,1fr)]">
      <a href="#content" onClick={(e) => { e.preventDefault(); document.getElementById('content')?.focus() }}
        className="sr-only focus:not-sr-only focus:absolute focus:z-10 focus:m-2 focus:rounded-lg focus:bg-surface focus:px-3 focus:py-2">{t().toContent}</a>
      <aside className="border-b border-line bg-surface lg:border-r lg:border-b-0">
        <div className="grid grid-cols-[1fr_auto] items-center gap-2 p-2 lg:sticky lg:top-0 lg:flex lg:h-dvh lg:flex-col lg:items-stretch lg:py-4">
          <p className="px-2 font-medium lg:pb-4 lg:text-center">APCL</p>
          <nav aria-label={t().screens} className="order-last col-span-2 flex gap-1 overflow-x-auto lg:order-none lg:flex-1 lg:flex-col">
            {SCREENS.map(({ id, key, icon: Icon }) => (
              <a key={id} href={link(id)} aria-current={id === current.id ? 'page' : undefined}
                className="flex min-h-9 shrink-0 items-center gap-1.5 rounded-lg px-2 text-[13px] whitespace-nowrap text-ink-2 transition-colors hover:bg-sunken hover:text-ink aria-[current=page]:bg-sunken aria-[current=page]:text-ink lg:min-h-14 lg:flex-col lg:justify-center lg:gap-1 lg:px-0 lg:text-xs">
                <Icon size={18} strokeWidth={1.5} aria-hidden />{t().nav[key]}
              </a>
            ))}
          </nav>
          <div className="lg:self-center">
            <Choice<Language> label={t().language} value={language} onChange={setLanguage} options={[['vi', 'VI'], ['en', 'EN']]} tight />
          </div>
        </div>
      </aside>
      <main id="content" tabIndex={-1} className="min-w-0 outline-none"><current.screen key={current.id} query={query} /></main>
    </div>
  )
}
